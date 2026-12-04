import numpy as np
import pandas as pd
from modules.bo import optimize_acqf_and_get_observation,BOLoop,InitialSamples
from modules.msr import raasp_ic_generator,RAASP_sampler
from modules.sumo import create_initial_tl_df,check_feasibility,update_green_times,ErrorFunctionRouteVersion,SumoSimulation,get_upper_bounds
import sumolib
from lxml import etree
import torch
import sympy as sp
from torch.quasirandom import SobolEngine
from modules.turbo import CustomThompsonSampler,tr_gp_fit,TurboLoop,TrustRegionInitialization,TRCandidatesGeneration
import argparse
from modules.sumo import create_gt_dataset
import argparse


def generate_gt_dataset(demand_scaling_factor=1.0):
    net=sumolib.net.readNet("Ingolstadt Network/ingolstadt.net.xml")
    tl_ids=[tl.getID() for tl in net.getTrafficLights()]
    num_replications=10
    cfg_file="Ingolstadt Network/InTAS_gt.sumocfg"
    output_dir="gt_data/"
    corridors_df=torch.load("./corridors_savings/corridors_df.pt",weights_only=False)
    epoch_index=f"gt_dsf_{demand_scaling_factor}"
    create_gt_dataset(corridors_df=corridors_df,
                      output_dir=output_dir,
                      epoch_index=epoch_index,
                      num_replications=num_replications,
                      cfg_file=cfg_file,
                      tl_ids=tl_ids,
                      demand_scaling_factor=demand_scaling_factor)



if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dsf",
        type=float,
        required=False,
        default=1.0
    )
    
    args = parser.parse_args()
    
    
    generate_gt_dataset(demand_scaling_factor=args.dsf)