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
from itertools import product
import os
import shutil
import random
import ast
from modules.gp import InitaliseGPModel,UpdatedFAFunctionLinearRegresion

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def prepare_sumo_files(method,annotation,rs,kernel_name="MaternKernel",mean_name="ConstantMean"):

    set_seed(rs)

    network_dir = "./Ingolstadt Network"

    original_additional = os.path.join(
        network_dir, "additional.xml"
    )

    original_config = os.path.join(
        network_dir, "InTAS.sumocfg"
    )

    additional_xml = os.path.join(
        network_dir, f"additional_{method}_{kernel_name}_{mean_name}_{annotation}_rs{rs}.xml"
    )

    cfg_file = os.path.join(
        network_dir, f"InTAS_{method}_{kernel_name}_{mean_name}_{annotation}_rs{rs}.sumocfg"
    )

    shutil.copy2(original_additional, additional_xml)
    shutil.copy2(original_config, cfg_file)

    tree = etree.parse(cfg_file)

    additional_files = tree.find(".//additional-files")

    if additional_files is None:
        raise ValueError("additional-files introuvable dans le sumocfg")

    additional_files.set("value", f"additional_{method}_{kernel_name}_{mean_name}_{annotation}_rs{rs}.xml")

    tree.write(cfg_file, encoding="UTF-8", xml_declaration=True)

    return cfg_file, additional_xml


def run_vanilla(method,
                id_init_sample,
                initial_length_scale_value,
                rs,
                kernel_name="MaternKernel",
                mean_name="ConstantMean",
                scaled=False,
                demand_scaling_factor=1.0,
                mean_hyperparameters=False,
                decreasing_weight=False,
                residual_GP=False):
    
    set_seed(rs)

    df_gt=pd.read_csv(f"./gt_data/df_gt_dsf_{demand_scaling_factor}_InTAS_1000.csv")
    df_gt=df_gt[df_gt["route_sum_length"]<=1000]
    #df_gt=pd.read_csv(f"./gt_data/df_gt_dsf_{demand_scaling_factor}_InTAS.csv")
    df_gt["route"]=df_gt["route"].apply(ast.literal_eval)
    
    additional_xml_gt="./Ingolstadt Network/additional_gt.xml"
    initial_tl_df=create_initial_tl_df(additional_xml_gt)
    initial_tl_df=initial_tl_df.sort_values(by=["tl","state"])

    niter=30
    init_df=torch.load(f"./initial_samples/init_df_{id_init_sample}_dsf_{demand_scaling_factor}_1000.pt",weights_only=False)
    #init_df=torch.load(f"./initial_samples/init_df_{id_init_sample}_dsf_{demand_scaling_factor}.pt",weights_only=False)
    init_df=init_df[10:15]
    output_dir="BO_output/"
    dtype=torch.double
    x_dim=98
    lower_bounds,upper_bounds=get_upper_bounds(initial_tl_df=initial_tl_df,df_gt=df_gt)
    bounds=torch.tensor(
        [lower_bounds,
        upper_bounds],
        dtype=dtype
    )



    if scaled:
        if mean_hyperparameters:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_mhp_rgp_clip"
            else:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_mhp_clip"
        elif decreasing_weight:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_dw_spear_rgp_clip"
            else:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_dw_spear_clip"
        else:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_rgp_clip"
            else:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_clip"
        initial_length_scale_value=initial_length_scale_value*np.sqrt(x_dim)

    else:
        if mean_hyperparameters:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_mhp_rgp_clip"
            else:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_mhp_clip"
        elif decreasing_weight:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_dw_spear_rgp_clip"
            else:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_dw_spear_clip"
        else:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_rgp_clip"
            else:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_1000_5_3_clip"



    """
    if scaled:
        if mean_hyperparameters:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_mhp_2_rgp"
            else:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_mhp_2"
        elif decreasing_weight:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_dw_rgp"
            else:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_dw"
        else:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}_rgp"
            else:
                annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_dsf{demand_scaling_factor}"
        initial_length_scale_value=initial_length_scale_value*np.sqrt(x_dim)

    else:
        if mean_hyperparameters:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_mhp_2_rgp"
            else:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_mhp_2"
        elif decreasing_weight:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_dw_rgp"
            else:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_dw"
        else:
            if residual_GP:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}_rgp"
            else:
                annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_dsf{demand_scaling_factor}"
    """

    net=sumolib.net.readNet("Ingolstadt Network/ingolstadt.net.xml")
    tl_ids=[tl.getID() for tl in net.getTrafficLights()]
    num_replications=5

    cfg_file, additional_xml = prepare_sumo_files(method=method,annotation=annotation,rs=rs,kernel_name=kernel_name,mean_name=mean_name)

    raw_samples=min(100*x_dim,5000)
    batch_size=1
    num_restarts_opti=5
    device=(torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))


    sumo_simulator=SumoSimulation(cfg_file=cfg_file,
                                    output_dir=output_dir,
                                    tl_ids=tl_ids,
                                    )

    corridors_df=torch.load("./corridors_savings/corridors_df.pt",weights_only=False)
    
    objective_function=ErrorFunctionRouteVersion(
        initial_tl_df=initial_tl_df,
        output_dir=output_dir,
        sumo_simulator=sumo_simulator,
        df_gt=df_gt,
        additional_xml=additional_xml,
        tl_ids=tl_ids,
        corridors_df=corridors_df
    )

    net_xml="Ingolstadt Network/ingolstadt.net.xml"
    fA_function=UpdatedFAFunctionLinearRegresion(df_gt=df_gt,
                                                 initial_tl_df=initial_tl_df,
                                                 net_file=net_xml,
                                                 dtype=dtype)

    gp_initializer=InitaliseGPModel(x_bounds=bounds,
                                    fA_function=fA_function,nu=2.5,
                                    )

    BO_instance=BOLoop(niter=niter,
                    init_df=init_df,
                    output_dir=output_dir,
                    bounds=bounds,
                    objective_function=objective_function,
                    dtype=dtype,
                    x_dim=x_dim,
                    device=device,
                    num_restarts_opti=num_restarts_opti,
                    raw_samples=raw_samples,
                    batch_size=batch_size,
                    initial_tl_df=initial_tl_df,
                    gp_initializer=gp_initializer,
                    fA_function=fA_function,
                    df_gt=df_gt
                    )


    BO_instance.run_loop(version="VANILLA",
                         initial_length_scale_value=initial_length_scale_value,
                         rs=rs,
                         annotation=annotation,
                         num_replications=num_replications,
                         kernel_name=kernel_name,
                         mean_name=mean_name,
                         demand_scaling_factor=demand_scaling_factor,
                         mean_hyperparameters=mean_hyperparameters,
                         decreasing_weight=decreasing_weight,
                         residual_GP=residual_GP,
                         decreasing_weight_mhp=False)



def run_msr(method,id_init_sample,initial_length_scale_value,rs,kernel_name="MaternKernel_default",mean_name="ConstantMean",scaled=True):
    set_seed(rs)

    niter=30
    init_df=torch.load(f"./initial_samples/init_df_{id_init_sample}.pt",weights_only=False)
    output_dir="BO_output/"
    dtype=torch.double
    x_dim=98
    lower_bounds=[5]*x_dim
    additional_xml_gt="./Ingolstadt Network/additional_gt.xml"
    initial_tl_df=create_initial_tl_df(additional_xml_gt)
    initial_tl_df=initial_tl_df.sort_values(by=["tl","state"])
    upper_bounds=get_upper_bounds(initial_tl_df)
    bounds=torch.tensor(
        [lower_bounds,
        upper_bounds],
        dtype=dtype
    )


    df_gt=pd.read_csv("./gt_data/df_gt_InTAS.csv")
    df_gt["route"]=df_gt["route"].apply(ast.literal_eval)
    net=sumolib.net.readNet("Ingolstadt Network/ingolstadt.net.xml")
    tl_ids=[tl.getID() for tl in net.getTrafficLights()]
    num_replications=5

    if scaled:
            annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}"
            initial_length_scale_value=initial_length_scale_value*np.sqrt(x_dim)
    else:
        annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}"

    cfg_file, additional_xml = prepare_sumo_files(method=method,annotation=annotation,rs=rs,kernel_name=kernel_name,mean_name=mean_name)

    raw_samples=min(100*x_dim,5000)
    batch_size=1
    num_restarts_opti=5
    device=(torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    raasp_sampler=RAASP_sampler(x_dim=x_dim,seed=rs)

    sumo_simulator=SumoSimulation(
                                    cfg_file=cfg_file,
                                    output_dir=output_dir,
                                    tl_ids=tl_ids,
                                    )

    corridors_df=torch.load("./corridors_savings/corridors_df.pt",weights_only=False)
    
    objective_function=ErrorFunctionRouteVersion(
        initial_tl_df=initial_tl_df,
        output_dir=output_dir,
        sumo_simulator=sumo_simulator,
        df_gt=df_gt,
        additional_xml=additional_xml,
        tl_ids=tl_ids,
        corridors_df=corridors_df
    )

    net_xml="Ingolstadt Network/ingolstadt.net.xml"
    fA_function=UpdatedFAFunctionLinearRegresion(df_gt=df_gt,
                                                    initial_tl_df=initial_tl_df,
                                                    net_file=net_xml,
                                                    dtype=dtype)

    gp_initializer=InitaliseGPModel(x_bounds=bounds,
                                    fA_function=fA_function,nu=2.5,
                                    )
    
    BO_instance=BOLoop(niter=niter,
                    init_df=init_df,
                    output_dir=output_dir,
                    bounds=bounds,
                    objective_function=objective_function,
                    dtype=dtype,
                    x_dim=x_dim,
                    device=device,
                    num_restarts_opti=num_restarts_opti,
                    raw_samples=raw_samples,
                    batch_size=batch_size,
                    initial_tl_df=initial_tl_df,
                    RAASP_sampler=raasp_sampler,
                    gp_initializer=gp_initializer)
    
    BO_instance.run_loop(version="MSR",
                         initial_length_scale_value=initial_length_scale_value,
                         rs=rs,
                         annotation=annotation,
                         num_replications=num_replications,
                         kernel_name=kernel_name,
                        mean_name=mean_name)

def run_turbo(method,id_init_sample,initial_length_scale_value,rs,kernel_name="MaternKernel_default",mean_name="ConstantMean",scaled=False):
    set_seed(rs)

    n_trust_regions=1
    x_dim=98
    niter=30
    tr_candidates_generator=TRCandidatesGeneration(x_dim=x_dim,seed=rs)


    output_dir="turbo_output/"
    dtype=torch.double
    x_dim=98
    lower_bounds=[5]*x_dim
    additional_xml_gt="./Ingolstadt Network/additional_gt.xml"
    initial_tl_df=create_initial_tl_df(additional_xml_gt)
    initial_tl_df=initial_tl_df.sort_values(by=["tl","state"])
    upper_bounds=get_upper_bounds(initial_tl_df)
    bounds=torch.tensor(
        [lower_bounds,
        upper_bounds],
        dtype=dtype
    )


    df_gt=pd.read_csv("./gt_data/df_gt_InTAS.csv")
    df_gt["route"]=df_gt["route"].apply(ast.literal_eval)
    net=sumolib.net.readNet("Ingolstadt Network/ingolstadt.net.xml")
    tl_ids=[tl.getID() for tl in net.getTrafficLights()]
    num_replications=5

    if scaled:
        annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}"
        initial_length_scale_value=initial_length_scale_value*np.sqrt(x_dim)
    else:
        annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}"

    

    cfg_file, additional_xml = prepare_sumo_files(method=method,annotation=annotation,rs=rs,kernel_name=kernel_name,mean_name=mean_name)

    batch_size=1

    sumo_simulator=SumoSimulation(
                                    cfg_file=cfg_file,
                                    output_dir=output_dir,
                                    tl_ids=tl_ids,
                                    )

    corridors_df=torch.load("./corridors_savings/corridors_df.pt",weights_only=False)

    objective_function=ErrorFunctionRouteVersion(
        initial_tl_df=initial_tl_df,
        output_dir=output_dir,
        sumo_simulator=sumo_simulator,
        df_gt=df_gt,
        additional_xml=additional_xml,
        tl_ids=tl_ids,
        corridors_df=corridors_df
    )

    trust_region_initial_df_list=torch.load(f"./initial_samples/init_df_{id_init_sample}.pt",weights_only=False)
    

    trust_region_initial_y_list=torch.load(f"./initial_samples/init_Y_{id_init_sample}.pt",weights_only=False)
    

    trust_region_initial_x_norm_list=torch.load(f"./initial_samples/init_X_norm_{id_init_sample}.pt",weights_only=False)
    

    trust_region_initial_df_list=[trust_region_initial_df_list]
    trust_region_initial_y_list=[trust_region_initial_y_list]
    trust_region_initial_x_norm_list=[trust_region_initial_x_norm_list]

    net_xml="Ingolstadt Network/ingolstadt.net.xml"
    fA_function=UpdatedFAFunctionLinearRegresion(df_gt=df_gt,
                                                    initial_tl_df=initial_tl_df,
                                                    net_file=net_xml,
                                                    dtype=dtype)

    gp_initializer=InitaliseGPModel(x_bounds=bounds,
                                    fA_function=fA_function,nu=2.5,
                                    )

    torbo_bo_launcher=TurboLoop(
        n_trust_regions=n_trust_regions,
        dim=x_dim,
        tr_candidates_generator=tr_candidates_generator,
        objective_function=objective_function,
        trust_region_initial_x_norm_list=trust_region_initial_x_norm_list,
        trust_region_initial_y_list=trust_region_initial_y_list,
        trust_region_initial_df_list=trust_region_initial_df_list,
        batch_size=batch_size,
        niter=niter,
        bounds=bounds,
        output_dir=output_dir,
        ei=False,
        gp_initializer=gp_initializer
    )


    torbo_bo_launcher.turbo_loop(initial_length_scale_value=initial_length_scale_value,
                                 rs=rs,
                                 annotation=annotation,
                                 num_replications=num_replications,
                                 kernel_name=kernel_name,
                                 mean_name=mean_name)



def run_turbo_ei(method,id_init_sample,initial_length_scale_value,rs,kernel_name="MaternKernel_default",mean_name="ConstantMean",scaled=False):
    set_seed(rs)

    n_trust_regions=1
    x_dim=98
    niter=30
    tr_candidates_generator=TRCandidatesGeneration(x_dim=x_dim,seed=rs)


    output_dir="turbo_output/"
    dtype=torch.double
    x_dim=98
    lower_bounds=[5]*x_dim
    additional_xml_gt="./Ingolstadt Network/additional_gt.xml"
    initial_tl_df=create_initial_tl_df(additional_xml_gt)
    initial_tl_df=initial_tl_df.sort_values(by=["tl","state"])
    upper_bounds=get_upper_bounds(initial_tl_df)
    bounds=torch.tensor(
        [lower_bounds,
        upper_bounds],
        dtype=dtype
    )


    df_gt=pd.read_csv("./gt_data/df_gt_InTAS.csv")
    df_gt["route"]=df_gt["route"].apply(ast.literal_eval)
    net=sumolib.net.readNet("Ingolstadt Network/ingolstadt.net.xml")
    tl_ids=[tl.getID() for tl in net.getTrafficLights()]
    num_replications=5

    if scaled:
        annotation=f"ls_{initial_length_scale_value}scaled_is{id_init_sample}_ei"
        initial_length_scale_value=initial_length_scale_value*np.sqrt(x_dim)
    else:
        annotation=f"ls_{initial_length_scale_value}_is{id_init_sample}_ei"

    

    cfg_file, additional_xml = prepare_sumo_files(method=method,annotation=annotation,rs=rs,kernel_name=kernel_name,mean_name=mean_name)

    batch_size=1

    sumo_simulator=SumoSimulation(
                                    cfg_file=cfg_file,
                                    output_dir=output_dir,
                                    tl_ids=tl_ids,
                                    )

    corridors_df=torch.load("./corridors_savings/corridors_df.pt",weights_only=False)

    objective_function=ErrorFunctionRouteVersion(
        initial_tl_df=initial_tl_df,
        output_dir=output_dir,
        sumo_simulator=sumo_simulator,
        df_gt=df_gt,
        additional_xml=additional_xml,
        tl_ids=tl_ids,
        corridors_df=corridors_df
    )

    trust_region_initial_df_list=torch.load(f"./initial_samples/init_df_{id_init_sample}.pt",weights_only=False)
    

    trust_region_initial_y_list=torch.load(f"./initial_samples/init_Y_{id_init_sample}.pt",weights_only=False)
    

    trust_region_initial_x_norm_list=torch.load(f"./initial_samples/init_X_norm_{id_init_sample}.pt",weights_only=False)
    

    trust_region_initial_df_list=[trust_region_initial_df_list]
    trust_region_initial_y_list=[trust_region_initial_y_list]
    trust_region_initial_x_norm_list=[trust_region_initial_x_norm_list]

    net_xml="Ingolstadt Network/ingolstadt.net.xml"
    fA_function=UpdatedFAFunctionLinearRegresion(df_gt=df_gt,
                                                    initial_tl_df=initial_tl_df,
                                                    net_file=net_xml,
                                                    dtype=dtype)

    gp_initializer=InitaliseGPModel(x_bounds=bounds,
                                    fA_function=fA_function,nu=2.5,
                                    )
    
    torbo_bo_launcher=TurboLoop(
        n_trust_regions=n_trust_regions,
        dim=x_dim,
        tr_candidates_generator=tr_candidates_generator,
        objective_function=objective_function,
        trust_region_initial_x_norm_list=trust_region_initial_x_norm_list,
        trust_region_initial_y_list=trust_region_initial_y_list,
        trust_region_initial_df_list=trust_region_initial_df_list,
        batch_size=batch_size,
        niter=niter,
        bounds=bounds,
        output_dir=output_dir,
        ei=True,
        gp_initializer=gp_initializer
    )


    torbo_bo_launcher.turbo_loop(initial_length_scale_value=initial_length_scale_value,
                                 rs=rs,
                                 annotation=annotation,
                                 num_replications=num_replications,
                                 kernel_name=kernel_name,
                                 mean_name=mean_name)



if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        type=str,
        required=False,
        choices=["vanilla","msr", "turbo","turbo_ei"]
    )

    parser.add_argument(
            "--initial_lengthscale",
            type=float,
            required=False
    )


    parser.add_argument(
                    "--scaled",
                    action="store_true",
                    default=False
    )

    parser.add_argument(
            "--kernel_name",
            type=str,
            required=False,
            default="MaternKernel_default"
        )


    parser.add_argument(
        "--mean_name",
        type=str,
        required=False,
        default="ConstantMean"
    )

    parser.add_argument(
        "--dsf",
        type=float,
        required=False,
        default=1.0
    )

    parser.add_argument(
        "--experiment_id",
        type=int,
        required=True
    )

    parser.add_argument(
        "--mean_hyperparameters",
        action="store_true",
        default=False
    )

    parser.add_argument(
        "--decreasing_weight",
        action="store_true",
        default=False
    )

    parser.add_argument(
        "--residual_GP",
        action="store_true",
        default=False
    )


    args = parser.parse_args()

    id_init_samples = [0, 1, 2]
    restarts = [0, 1, 2]

    experiments = list(product(id_init_samples, restarts))

    if args.experiment_id >= len(experiments):
        parser.error("Invalid experiment_id")

    id_init_sample, rs = experiments[args.experiment_id]

    print(f"Experiment ID: {args.experiment_id}")
    print(f"Initial sample: {id_init_sample}")
    print(f"Restart: {rs}")


    if args.method=="vanilla":
        run_vanilla(method=args.method,
                    id_init_sample=id_init_sample,
                    initial_length_scale_value=args.initial_lengthscale,
                    rs=rs,
                    scaled=args.scaled,
                    kernel_name=args.kernel_name,
                    mean_name=args.mean_name,
                    demand_scaling_factor=args.dsf,
                    mean_hyperparameters=args.mean_hyperparameters,
                    decreasing_weight=args.decreasing_weight,
                    residual_GP=args.residual_GP)
        
    elif args.method=="msr":
        run_msr(method=args.method,
                id_init_sample=id_init_sample,
                initial_length_scale_value=args.initial_lengthscale,
                rs=rs,
                scaled=args.scaled,
                kernel_name=args.kernel_name,
                mean_name=args.mean_name)
        
    elif args.method=="turbo":
        run_turbo(method=args.method,
                  id_init_sample=id_init_sample,
                  initial_length_scale_value=args.initial_lengthscale,
                  rs=rs,
                  scaled=args.scaled,
                  kernel_name=args.kernel_name,
                  mean_name=args.mean_name)
        
    elif args.method=="turbo_ei":
        run_turbo_ei(method=args.method,
                     id_init_sample=id_init_sample,
                     initial_length_scale_value=args.initial_lengthscale,
                     rs=rs,
                     scaled=args.scaled,
                     kernel_name=args.kernel_name,
                     mean_name=args.mean_name)



