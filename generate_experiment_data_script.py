import torch
from modules.sumo import SumoSimulation,create_initial_tl_df,get_upper_bounds,ExtractRoutesGreenTimes
from modules.training_dataset_generation import CreateExperimentData
from modules.gp import UpdatedFAFunctionLinearRegresion
import os
import shutil
import random
import numpy as np
from lxml import etree
import pandas as pd
import sumolib
import argparse


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def prepare_sumo_files(rs,dsf=1.0):
    set_seed(rs)
    network_dir = "./Ingolstadt Network"

    original_additional = os.path.join(
        network_dir, "additional.xml"
    )

    original_config = os.path.join(
        network_dir, "InTAS.sumocfg"
    )

    additional_xml = os.path.join(
        network_dir, f"additional_experiment_dsf{dsf}_rs{rs}.xml"
    )

    cfg_file = os.path.join(
        network_dir, f"InTAS_experiment_dsf{dsf}_rs{rs}.sumocfg"
    )

    shutil.copy2(original_additional, additional_xml)
    shutil.copy2(original_config, cfg_file)

    tree = etree.parse(cfg_file)

    additional_files = tree.find(".//additional-files")

    if additional_files is None:
        raise ValueError("additional-files introuvable dans le sumocfg")

    additional_files.set("value", f"additional_experiment_dsf{dsf}_rs{rs}.xml")

    tree.write(cfg_file, encoding="UTF-8", xml_declaration=True)

    return cfg_file, additional_xml


def generate_exerimental_data(rs,dsf=1.0):
    set_seed(rs)
    df_gt=pd.read_csv(f"./gt_data/df_gt_dsf_{dsf}_InTAS.csv")
    additional_xml_gt="./Ingolstadt Network/additional_gt.xml"
    initial_tl_df=create_initial_tl_df(additional_xml_gt)
    initial_tl_df=initial_tl_df.sort_values(by=["tl","state"])
    x_dim=98
    lower_bounds,upper_bounds=get_upper_bounds(initial_tl_df=initial_tl_df,df_gt=initial_tl_df)
    dtype=torch.double
    x_bounds=torch.tensor(
            [lower_bounds,
            upper_bounds],
            dtype=dtype
    )

    net_file="Ingolstadt Network/ingolstadt.net.xml"
    net=sumolib.net.readNet("Ingolstadt Network/ingolstadt.net.xml")
    tl_ids=[tl.getID() for tl in net.getTrafficLights()]


    cfg_file, additional_xml = prepare_sumo_files(rs=rs,dsf=dsf)

    output_dir="experiment_data/"

    sumo_simulator=SumoSimulation(cfg_file=cfg_file,
                                    output_dir=output_dir,
                                    tl_ids=tl_ids,
                                    )

    corridors_df=torch.load("./corridors_savings/corridors_df.pt",weights_only=False)

    routes_green_time_extractor=ExtractRoutesGreenTimes(df_gt=df_gt,
                                                        net_file=net_file,
                                                        initial_tl_df=initial_tl_df)

    fA_function=UpdatedFAFunctionLinearRegresion(df_gt=df_gt,
                                                     initial_tl_df=initial_tl_df,
                                                     net_file=net_file,
                                                     dtype=dtype)

    

    experiment_data_generator=CreateExperimentData(corridors_df=corridors_df,
                                                   df_gt=df_gt,
                                                   sumo_simulator=sumo_simulator,
                                                   output_dir=output_dir,
                                                   rs=rs,
                                                   x_bounds=x_bounds,
                                                   initial_tl_df=initial_tl_df,
                                                   additional_xml=additional_xml,
                                                   tl_ids=tl_ids,
                                                   routes_green_time_extractor=routes_green_time_extractor,
                                                   fA_function=fA_function,
                                                   dsf=dsf)
    
    experiment_data_generator.experimental_dataset_generation()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
                    "--rs",
                    type=int,
                    required=False
    )
    parser.add_argument(
                    "--dsf",
                    type=float,
                    required=False,
                    default=1.0
    )
    args = parser.parse_args()
    generate_exerimental_data(rs=args.rs,dsf=args.dsf)