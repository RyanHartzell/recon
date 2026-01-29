# RH: basic reconstruction pipeline using nvblox_torch for tsdf integration
#       - rosbags used for unified reading of our data bags
#       - bilinear interpolation for pose
#       - read depth first, associate color and pose within slop, get latest camera_info for intrinsics
#       - extract final colored mesh at whatever resolution I can support

from typing import Dict, List, Union
import argparse
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.image import message_to_cvimage
import torch
from torch.utils.data.dataset import Dataset
from torch.utils.data.dataloader import DataLoader
from datetime import timedelta
from scipy.spatial.transform import Rotation as R
from pathlib import Path
import sys

from nvblox_torch.mapper import Mapper
from nvblox_torch.mapper_params import MapperParams, ProjectiveIntegratorParams

#class DataSample:
#    def __init__(self, depth, color, intrinsics, pose)
#        self.depth = depth # Tensor -> HxWx1
#        self.color = color # Tensor -> HxWx3
#        self.intr = intrinsics # Tensor -> Vec(9) K
#        self.pose = pose # Tensor -> 4x4 TF

class ROS2BagsDataset(Dataset):
    def __init__(self, bags, color_topic, depth_topic, caminfo_topic, pose_topic, interp=None, slop=0.03, nudge=0.0, device='cuda'):
        super().__init__()
        # self.root = root
        self.device = device
        self.nudge = nudge * 1e9

        print(f"Reading from bags: {bags}")
        self.bags = bags
        self.reader = AnyReader(bags) # bags should be list of Paths
        self.reader.open()
        print(f"Available topics:  {self.reader.topics.keys()}")
        self.reader.close()

        self.topics = {'color': color_topic,
                       'depth': depth_topic,
                       'info': caminfo_topic,
                       'pose': pose_topic}

        self.slop = slop * 1e9 # Convert to nanoseconds

        # Indices
        self.depths = [] # List(Tuple(time_ns, depth_np))
        self.intrinsics = [] # List(Tuple(time_ns, intrinsics_np))
        self.read_keyframe_times() # Fill the depths and intrinsics
        # self.cpconns = [x for x in self.reader.connections if x.topic in [self.topics['color'], self.topics['pose']]]

        del self.reader # Delete to make sure stuff closes?

        # What'd we get here? Print out some stats
        print(f"Finished dataset init. Stats:")
        print(f"\tFound {len(self.depths)} depth frames.")
        print(f"\tFound {len(self.intrinsics)} camera intrinsic messages.")

    def read_keyframe_times(self):
        try:
            self.reader.open()

            # Load depths and camera infos
            connections = [x for x in self.reader.connections if x.topic in [self.topics['depth'], self.topics['info']]]
            for conn, ts, raw in self.reader.messages(connections=connections):
                msg = self.reader.deserialize(raw, conn.msgtype)
                if conn.topic == self.topics['depth']:
                    # Unpack depth
                    self.depths.append((ts, message_to_cvimage(msg).astype(np.float32)))
                if conn.topic == self.topics['info']:
                    # Unpack camera info
                    self.intrinsics.append((ts, self.get_intrinsics(msg)))

        finally:
            self.reader.close()

    # Hardcoded for now because the first one is fine (doesn't change)
    def find_latest_K(self, t):
        ind = 0 # Should instead be the latest timestamp BEFORE t
        return self.intrinsics[ind]

    def find_nearest(self, target_t, src, k=1):
        # k=1, returns nn; k=2 returns nearest before and after t
        msgs = []
        if src:
            if k==1:
                msgs.append(min(src, key=lambda x: abs(x[0] - target_t))[1]) # Ditch ts

            if k==2:
                pass

        # For ease of use, returns nearest msgs of len k
        return msgs

    def interp_pose(self, t, t1, t2, p1, p2):
        # Find nearest two poses and perform SLERP
        # use my other impl
        pose = None
        return pose

    def get_intrinsics(self, cam_info):
        fx, fy = cam_info.k[0], cam_info.k[4]
        cx, cy = cam_info.k[2], cam_info.k[5]

        intrinsic = np.asarray([k for k in cam_info.k]).reshape(3,3) # NOTE: THIS REQUIRES FLAT K MATRIX
        # intrinsic = torch.tensor(intrinsic, dtype=torch.float32, device=self.device)

        return intrinsic

    @staticmethod
    def get_pose_matrix(pose_msg, msg_type) -> np.ndarray:
        """Convert ROS PoseStamped/Odometry msg to 4x4 matrix."""
        # Handle different message types if necessary
        # Assuming geometry_msgs/msg/Pose or PoseStamped
        if hasattr(pose_msg, 'pose'):
            p = pose_msg.pose
        else:
            p = pose_msg

        T = np.eye(4)

        if msg_type == 'gantry_interfaces/msg/GantryState':
            # For now, assume 2D plane, orientation doesn't change
            T[:3,:3] = np.eye(3)

            T[:3,3] = np.r_[
                p.encoder_c, # Carriage is x dir
                (p.encoder_e + p.encoder_w) / 2., # Take average for y dir
                0. # This would normally be set to the actual height (hopefully constant...) of the cart w.r.t MLSS origin
            ]

        else:

            pos = p.position
            rot = p.orientation

            T[:3, 3] = [pos.x, pos.y, pos.z]
            r = R.from_quat([rot.x, rot.y, rot.z, rot.w])
            T[:3, :3] = r.as_matrix()

        return T

    def __len__(self) -> int:
        return len(self.depths)

    def __getitem__(self, index: int) -> dict:
        # Use depths[index] as our anchor
        depth = self.depths[index][1]
        depth_ts = self.depths[index][0]

        depth = depth.astype(np.float32) / 1000
        depth = torch.tensor(depth, device=self.device)
        depth = depth.squeeze()
        depth = depth.unsqueeze(dim=-1)

        # Get nearest color and pose messages within slop (optionally apply bilinear interp)
        colors = []
        poses = []

        # Surely there must be a better way - but running into issues with generated messages (probs trying to iterate too many times)
        NUDGE = self.nudge
        OFFSET = 409016.02765631676 * 1e9  + NUDGE # RH: Crux of the problem is our offset between time of MastCam bag and Rosey bag

        # LIDAR ONLY - NO OFFSET - SAME BAG!!!
        with AnyReader(self.bags) as reader:
            for conn, ts, raw in reader.messages(start=int(depth_ts-self.slop), stop=int(depth_ts+self.slop)):
                msg = reader.deserialize(raw, conn.msgtype)
                if conn.topic == self.topics['color']:
                    # Handle color
                    colors.append((ts, message_to_cvimage(msg, 'rgb8')))
                elif conn.topic == self.topics['pose']:
                    # Handle pose
                    poses.append((ts, self.get_pose_matrix(msg, conn.msgtype)))

#        # POSE BAG == APPLY OFFSET
#        with AnyReader([self.bags[0]]) as reader:
#            for conn, ts, raw in reader.messages(start=int(depth_ts-self.slop+OFFSET), stop=int(depth_ts+self.slop+OFFSET)):
##                print(conn.topic)
#                msg = reader.deserialize(raw, conn.msgtype)
#                if conn.topic == self.topics['color']:
#                    # Handle color
#                    colors.append((ts, message_to_cvimage(msg, 'rgb8')))
#                elif conn.topic == self.topics['pose']:
#                    # Handle pose
#                    poses.append((ts, self.get_pose_matrix(msg, conn.msgtype)))
#
#        with AnyReader([self.bags[1]]) as reader:
#            for conn, ts, raw in reader.messages(start=int(depth_ts-self.slop), stop=int(depth_ts+self.slop)):
##                print(conn.topic)
#                msg = reader.deserialize(raw, conn.msgtype)
#                if conn.topic == self.topics['color']:
#                    # Handle color
#                    colors.append((ts, message_to_cvimage(msg, 'rgb8')))
#                elif conn.topic == self.topics['pose']:
#                    # Handle pose
#                    poses.append((ts, get_pose_matrix(msg, conn.msgtype)))

        print(f"Found: {len(colors)} color frames and {len(poses)} pose frames. Iter: {index}")

        if not colors or not poses:
            return {'depth': depth, 'color': [], 'K': [], 'pose': []} # Handle case where we need to drop the frame and advance

        # Find nearest and optionally interp pose
        pose = self.find_nearest(depth_ts, poses)[0]
        color = self.find_nearest(depth_ts, colors)[0]

        # Process pose
        pose = torch.tensor(pose, device=self.device, dtype=torch.float32)

        # Process color
        color = torch.tensor(color, device=self.device, dtype=torch.uint8)

        # Get latest camera_info -> intrinsics
        intrinsics =  torch.from_numpy(self.find_latest_K(depth_ts)[1]).float()

        # Clean up data to be tensors!!!! And put them on our device!!!!

        return {'depth': depth, 'color': color, 'K': intrinsics, 'pose': pose}


# From NVIDIA Tutorial, w/ mods
def process_frame(idx: int,
                  mapper: Mapper,
                  data: Dict[str, torch.Tensor] | None) -> None:
    """
    Process a single frame of data.

    Args:
        idx: The frame index
        mapper: NVBlox mapper instance for 3D reconstruction
        data: Dictionary containing frame data (depth, rgba, pose, intrinsics)
    """
    if ([] in data.values()):
        # Could not construct valid data sample within slop constraint
        return

    # Index by 0 for 0th sample in batch
    depth: torch.Tensor = data['depth'][0].squeeze(-1)
    color: torch.Tensor = data['color'][0]
    pose: torch.Tensor = data['pose'][0].cpu()
    intrinsics: torch.Tensor = data['K'][0]


    print(f"{pose.shape}")
    print(f"{intrinsics.shape}")

    # Basic reconstruction
    mapper.add_depth_frame(depth, pose, intrinsics)
    mapper.add_color_frame(color, pose, intrinsics)

#    # Only extract and add deep features to the reconstruction if requested.
#    feature_mesh = None
#    if feature_extractor is not None and idx % INTEGRATE_DEEP_FEATURES_EVERY_N_FRAMES == 0:
#        # Extract features.
#        feature_frame = feature_extractor.compute(rgb)
#        # nvblox accepts feature images of type float16, contiguous in memory.
#        feature_frame = feature_frame.type(torch.float16).contiguous()
#        mapper.add_feature_frame(feature_frame, pose, intrinsics)
#        mapper.update_feature_mesh()
#        feature_mesh = mapper.get_feature_mesh()

#    if visualizer is not None:
#        mapper.update_color_mesh()
#        color_mesh = mapper.get_color_mesh()
#        visualizer.visualize(color_mesh=color_mesh, feature_mesh=feature_mesh, camera_pose=pose)

def setup_parser():
    parser = argparse.ArgumentParser(description="Merge ROS2 bags and reconstruct fragments.")
    parser.add_argument("bags", nargs='+', type=Path, help="Path to ROS2 bags with RGBD camera data and pose information")
    parser.add_argument("--out", type=Path, required=True, help="Output mesh file")
    parser.add_argument("--pose", type=str, required=True, help="Topic for pose stream")
    parser.add_argument("--color", type=str, required=True, help="Topic for color (RGB) stream")
    parser.add_argument("--caminfo", type=str, required=True, help="Topic for color camera_info information")
    parser.add_argument("--depth", type=str, required=True, help="Topic for depth stream")
    parser.add_argument("--voxel_size_m", type=float, default=0.01, help="Size of voxels in reconstruction")
    parser.add_argument("--slop", type=float, default=0.05, help="Sync slop in seconds")
    parser.add_argument("--num_frames", type=int, default=-1, help="Number of frames to process")
    parser.add_argument("--nudge", type=float, default=0.0, help="Added to offset to nudge alignment of pose with imagery one way or another.")
    return parser

if __name__=="__main__":
    # Read options from command line
    args = setup_parser().parse_args()
    print(args.pose)

    dataloader = DataLoader(
                        ROS2BagsDataset(args.bags, args.color, args.depth, args.caminfo, args.pose, slop=args.slop, nudge=args.nudge),
                        batch_size=1,
                        shuffle=False,
                        num_workers=0
                    )

    # Create mapper
    projective_integrator_params = ProjectiveIntegratorParams()
    projective_integrator_params.projective_integrator_max_integration_distance_m = 4.0
    mapper_params = MapperParams()
    mapper_params.set_projective_integrator_params(projective_integrator_params)

    # Create the mapper
    mapper = Mapper(
        voxel_sizes_m=args.voxel_size_m,
        mapper_parameters=mapper_params,
    )

    # Process frames
    for idx, data in enumerate(dataloader):
        print(f'Integrating frame: {idx}')
        process_frame(idx, mapper, data)

        if args.num_frames and idx > args.num_frames:
            break

    # Save mesh (and possibly checkpoints as we go?)
    if args.out:
        print(f'Saving mesh at {args.out}')
        mapper.update_color_mesh()
        mapper.get_color_mesh().save(str(args.out))
    else:
        print('No mesh path passed, not saving mesh.')

    print('Done.')
