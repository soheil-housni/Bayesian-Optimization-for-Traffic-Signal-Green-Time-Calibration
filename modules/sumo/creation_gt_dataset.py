from .vehroute_df_preprocessing import create_vehroute_df
from .extract_route_average_traveltime import get_route_average_traveltime
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import time
from .sumo_simulation import SumoSimulation
import numpy as np

def run_single_simulation(
                          epoch_index,
                          rep,
                          cfg_file,
                          output_dir,
                          tl_ids,
                          demand_scaling_factor):
    time.sleep(rep*1)
    gt_sumo_simulator=SumoSimulation(cfg_file=cfg_file,output_dir=output_dir,tl_ids=tl_ids)
    gt_sumo_simulator.simulation(epoch_index=epoch_index,rep=rep,demand_scaling_factor=demand_scaling_factor)

def create_gt_dataset(
        corridors_df,
        output_dir,
        epoch_index,
        num_replications,
        cfg_file,
        tl_ids,
        demand_scaling_factor=1.0,
        num_workers=5
):
    df_gt=None
    
    args_list=[(
                epoch_index,
                rep,
                cfg_file,
                output_dir,
                tl_ids,
                demand_scaling_factor) for rep in range(num_replications)]
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(run_single_simulation, *args) for args in args_list]
        for f in futures:
            f.result()  

    for rep in range(num_replications):
        #vehroute_df=create_vehroute_df(f"Ingolstadt Network/{output_dir}{epoch_index}_{rep}_InTAS.vehroute.xml")
        corridors_df_copy=corridors_df.copy()
        #corridors_df_copy["route_average_traveltime"]=corridors_df_copy.apply(get_route_average_traveltime,args=(vehroute_df,),axis=1)
        df_sim=pd.read_csv(f"{output_dir}{epoch_index}_{rep}_InTAS.travel_times.csv")
        tt_dict_gt = df_sim.set_index("edge_id")["traveltime"].to_dict()
        corridors_df_copy["verif"]=corridors_df_copy["route"].apply(filtering,args=(df_sim,))
        corridors_df_copy=corridors_df_copy[corridors_df_copy["verif"]]

        corridors_df_copy["route_average_traveltime"]=corridors_df_copy.apply(extract_route_traveltime,args=(tt_dict_gt,),axis=1)
        corridors_df_copy=corridors_df_copy.dropna(subset=["route_average_traveltime"])
        corridors_df_copy["route_delay_factor"]=corridors_df_copy["route_average_traveltime"]/corridors_df_copy["route_sum_ff_tt"]

        corridors_df_copy.to_csv(f"./{output_dir}corridors_df_copy_{rep}.csv")

        if df_gt is None:
            df_gt=corridors_df_copy
        else:
            df_gt=pd.concat([df_gt,corridors_df_copy],axis=0)

    df_gt=df_gt.groupby("route_id").agg({"route_average_traveltime":"mean","route_delay_factor":"mean"})
    df_gt=pd.merge(df_gt,corridors_df,how="left",on="route_id")

    #df_gt=df_gt[df_gt["route_sum_length"]<=1000].reset_index()
    df_gt=df_gt.sort_values(by="route_id")
    
    total_demand=df_gt["route_demand"].sum()
    df_gt["route_weight"]=df_gt["route_demand"]/total_demand

    #df_gt.to_csv(f"./{output_dir}df_{epoch_index}_InTAS_1000.csv")
    df_gt.to_csv(f"./{output_dir}df_{epoch_index}_InTAS.csv")


def extract_route_traveltime(row,tt_dict):
    route=row["route"]
    route_traveltime=[]
    for edge in route:
        route_traveltime.append(tt_dict[edge])
    return np.sum(route_traveltime)

def filtering(route,df_sim):
    verif=True
    for edge in route:
        if edge not in df_sim["edge_id"].values:
            verif=False
    return verif