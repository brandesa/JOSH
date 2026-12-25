EVAL_XHALL = [
    "exo-standing_s1_xhall_01",
    "exo-standing_s4_xhall_01",
    "exo-standing_s5_xhall_01",
    "exo-standing_s6_xhall_01",
    "exo-walking_s1_xhall_01",
    "exo-walking_s4_xhall_01",
    "exo-walking_s5_xhall_01",
    "exo-high-object_s4_xhall_01",
    "exo-high-object_s5_xhall_01",
    "exo-high-object_s6_xhall_01",
    "exo-cliff-stones_s4_xhall_01",
    "exo-cliff-stones_s5_xhall_01",
    "exo-parkour_s1_xhall_01",
    "exo-parkour_s4_xhall_01",
    "exo-parkour_s5_xhall_01",
    "exo-parkour_s6_xhall_01",
]

EXOMC_XHALL = [
    "exomc-parkour_xhall_01",
    "exomc-parkour_xhall_02",
    "exomc-parkour_xhall_03",
    "exomc-parkour_xhall_04",
    "exomc-parkour_xhall_05",
    "exomc-parkour_xhall_06",
]

LEE = [
    "double-stairs_lee_01",
    "double-stairs_lee_02",
]

XHALL1 = [
    "stepping-stones_xhall_01",
    "high-object_xhall_01",
    "double-high-object_xhall_01",
    "narrow-path_xhall_01",
    "cliff-path_xhall_01",
    "crawling_xhall_01",
]

XHALL2 = [
    "exomc-parkour_xhall_01",
    "exomc-parkour_xhall_02",
    "exomc-parkour_xhall_03",
    "exomc-parkour_xhall_04",
    "exomc-parkour_xhall_05",
    "exomc-parkour_xhall_06",
]

XHALL3 = [
    "exo-standing_s1_xhall_01",
    # "exo-standing_s4_xhall_01",
    # "exo-standing_s5_xhall_01",
    "exo-standing_s6_xhall_01",
    # "exo-walking_s1_xhall_01",
    "exo-walking_s4_xhall_01",
    # "exo-walking_s5_xhall_01",
    "exo-high-object_s4_xhall_01",
    "exo-high-object_s5_xhall_01",
    # "exo-high-object_s6_xhall_01",
    # "exo-cliff-stones_s4_xhall_01",
    "exo-cliff-stones_s5_xhall_01",
    # "exo-parkour_s4_xhall_01",
    # "exo-parkour_s5_xhall_01",
]

GYM = [
    "climbing_s3_gym_01",
    "crawling_s3_gym_01",
    "double-high-object_s2_gym_01",
    "overhang-object_s2_gym_03",
    "parkour_s1_gym_01",
    "parkour_s1_gym_02",
    "parkour_s1_gym_03",
    "parkour_s3_gym_01",
    "walking_s2_gym_01",
]

GYM2 = [
    # "parkour_s1_gym_04",
    # "parkour_s1_gym_05",
    # "parkour_s1_gym_06",
    "parkour_s1_gym_07",
    # "parkour_s1_gym_08"
]

BZB = [
    # "crawling_s1_bzb_01",
    # "crawling_s1_bzb_02", # 600-1200
    # "crawling_s1_bzb_03",       
    # "cliff_s4_bzb_01",
    # "cliff_s4_bzb_02",
    # "cliff-jump_s4_bzb_01",
    # "cliff-jump_s4_bzb_02",
    # "cliff-jump_s7_bzb_01",
    # "cliff-jump_s8_bzb_01",
    # "window_s4_bzb_01",
    # "rescue_s4_bzb_01",
    "rocky-path_s7_bzb_01",
    "rocky-path_s7_bzb_02",
    # "window-rocky_s7_bzb_01",
    # "window-rocky_s7_bzb_02",
    # "walking_s7_bzb_01",
    # "walking_rocky_s7_bzb_01",
    # "walking_rocky_s7_bzb_02",
    # "cliff-jump_s7_bzb_01",
    # "cliff_s8_bzb_01",
    # "cliff-jump_s8_bzb_01",
    # "window_s8_bzb_01",
    # "rescue_s8_bzb_01",
    # "rocky-path_s8_bzb_01",
]

EVAL = XHALL2 + XHALL3
ALL = EVAL + LEE + XHALL1 + GYM + GYM2 + BZB
JOSH = XHALL3 #GYM2 + BZB #["walking_s2_gym_01"]
ONE = ["exo-high-object_s4_xhall_01"]

import subprocess
from pathlib import Path

import argparse
import traceback
import numpy as np
import argparse
import time 
import shutil


def log_error(path: Path, seq_name: str, exc: BaseException) -> None:
    """Append an error with traceback to the error log file."""
    log_path = path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(f"\n=== Error: {seq_name} ===\n")
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=f)
        f.write("\n")

def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JOSH EVAL on Human Terrain Data Generation.")
    parser.add_argument("--sequence", type=str, default='', help="Specific sequence to process.")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    seq_root = Path("/home/brandesa/mt/human_terrain_generation/data/sequences")
    seq_logs = Path("/home/brandesa/mt/human_terrain_generation/logs/sequences")
    logs_root = Path("/home/brandesa/mt/JOSH/logs")
    root = Path("/home/brandesa/mt/JOSH")

    if args.sequence != '':
        sequences = [args.sequence]
    else:
        sequences = JOSH
        
        
    for seq in sequences:
        print(f"[INFO]: Starting processing for sequence {seq}")
        # Create SequenceContext
        data_dir = seq_root / seq
        logs_dir = seq_logs / seq

        try:
            #get data length
            data = np.load(data_dir / "full_sequence.npz", allow_pickle=True)
            images_array = data['aria_obs_rgb_imgs']
            length = images_array.shape[0]
    
            #iterate over chunks of 300 frames (10 seconds at 30 fps)
            chunk_size = 300
            start_index = 0
            end_index = 0
            
            for i in range(start_index, length, chunk_size):
                relative_start_index = i
                if i + chunk_size > length:
                    if i == start_index:
                        raise ValueError(f"Chunk size {chunk_size} is larger than the total number of frames {length - start_index}.")
                    end_index = i
                    break
                
                print(f"[INFO]: Processing sequence {seq}, frames {i} to {i + chunk_size}")
                # input_folder = f"data/runs/{seq}/{seq}_{relative_start_index:05d}"
                input_folder = f"../../../../media/brandesa/57AD2892789A5D15/data/runs/{seq}/{seq}_{relative_start_index:05d}"
                command_run = ["bash", "josh_run.sh", str(data_dir / "full_sequence.npz"), input_folder, str(i), str(i + chunk_size)]
                try:
                    subprocess.run(command_run)
                except subprocess.CalledProcessError as e:
                    print(f"Error occurred while processing sequence {seq}: {e}")
                    log_error(logs_root / seq / f"run_{relative_start_index:05d}.log", seq, e)
            

            #empty mast3r forward results folder
            mast3r_output_folder = Path(f"{root}/data/mast3r_results/forward")
            if mast3r_output_folder.exists():
                shutil.rmtree(mast3r_output_folder)
            mast3r_output_folder.mkdir(parents=True, exist_ok=True)

            # base_folder = f"{seq}/{seq}"  
            # command_aggregate = ["bash", "josh_aggregate.sh", base_folder, str(start_index), str(end_index)]
            
            # subprocess.run(command_aggregate, check=True, capture_output=True, text=True)
            
            # output_folder = logs_dir / "josh"
            # output_folder.mkdir(parents=True, exist_ok=True)
            # #llok for a file in base_folder + "_agg" with the name "scene_{start_index}_{end_index}.pkl" and copy it to output_folder with the name "scene_{start_index}_{end_index}_{timestamp}.pkl"
            # agg_file = Path(f"{root}/data/runs/{base_folder}_agg/josh/scene_{start_index}_{end_index}.pkl")
            # if agg_file.exists():
            #     shutil.copy(agg_file, output_folder / f"scene_{start_index}_{end_index}.pkl")
        
                
        except subprocess.CalledProcessError as e:
            print(f"Error during aggregation for sequence {seq}: {e}")
            log_error(logs_root / seq / "agg.log", seq, e)
        
        except Exception as e:
            print(f"Unexpected error for sequence {seq}: {e}")
            log_error(logs_root / seq / "agg.log", seq, e)
        
        except KeyboardInterrupt:
            print(f"Processing for sequence {seq} was interrupted by the user.")
            log_error(logs_root / seq / "agg.log", seq, KeyboardInterrupt("Processing interrupted by user"))