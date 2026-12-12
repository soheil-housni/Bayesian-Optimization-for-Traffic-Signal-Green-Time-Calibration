import numpy as np
import os
import shutil
import traci
import pandas as pd
import xml.etree.ElementTree as ET
import time
from concurrent.futures import ProcessPoolExecutor
from torch.quasirandom import SobolEngine
from botorch.utils.transforms import unnormalize,normalize
from modules.sumo import check_feasibility
from modules.sumo import SumoSimulation
from modules.sumo import update_green_times
import torch
import numpy as np

def run_single_simulation(rep,
                         epoch_index,
                         cfg_file,
                         output_dir,
                         tl_ids,
                         corridors_df,
                         df_gt,
                         dsf):
    
    time.sleep(rep * 2.0)
           
    sumo_simulator = SumoSimulation(
    cfg_file=cfg_file,
    output_dir=output_dir,
    tl_ids=tl_ids
    )
    sumo_simulator.simulation(epoch_index=epoch_index, rep=rep,demand_scaling_factor=dsf)

    df_sim=pd.read_csv(f"{output_dir}{epoch_index}_{rep}_InTAS.travel_times.csv")
    tt_dict_sim = df_sim.set_index("edge_id")["traveltime"].to_dict()

    corridors_df_sim=corridors_df.copy()
    corridors_df_sim["verif"]=corridors_df_sim["route"].apply(filtering,args=(df_sim,))
    corridors_df_sim=corridors_df_sim[corridors_df_sim["verif"]]
    corridors_df_sim["route_average_traveltime"]=corridors_df_sim.apply(extract_route_traveltime,args=(tt_dict_sim,),axis=1)
    corridors_df_sim["route_delay_factor"]=corridors_df_sim["route_average_traveltime"]/corridors_df_sim["route_sum_ff_tt"]

    df=pd.merge(df_gt,corridors_df_sim[["route_id","route_average_traveltime","route_delay_factor"]],how="left",on="route_id",suffixes=["_gt","_sim"])
    df=df.sort_values(by=["route_id"])

    return df


class CreateExperimentData():

    def __init__(self,
                 df_gt,
                 corridors_df,
                 sumo_simulator,
                 output_dir,
                 rs,
                 x_bounds,
                 initial_tl_df,
                 additional_xml,
                 tl_ids,
                 routes_green_time_extractor,
                 fA_function,
                 x_dim=98,
                 num_replications=5,
                 n_samples=30,
                 dtype=torch.double,
                 dsf=1.0
                 ):

        self.output_dir=output_dir

        self.num_replications=num_replications

        self.n_samples=n_samples

        self.df_gt=df_gt
        self.df_gt=self.df_gt.sort_values(by=["route_id"])

        self.corridors_df=corridors_df
        self.corridors_df=self.corridors_df.sort_values(by=["route_id"])

        self.sumo_simulator=sumo_simulator    

        self.x_dim=x_dim

        self.tl_ids=tl_ids

        self.rs=rs
        self.sobol_engine=SobolEngine(dimension=self.x_dim,scramble=True,seed=self.rs)    

        self.x_bounds=x_bounds       

        self.initial_tl_df=initial_tl_df

        self.additional_xml=additional_xml

        self.dtype=dtype

        self.routes_green_time_extractor=routes_green_time_extractor

        self.dsf=dsf

        self.fA_function=fA_function


    def experimental_dataset_generation(self,num_workers=5):
        total_df=None
        for i in range(self.n_samples):
            df_gt=self.df_gt.copy()
            df_gt=df_gt.sort_values(by=["route_id"])
            print(f"---------Sample number {i}---------------")
            g_vec_norm=self.sobol_engine.draw(1).to(dtype=self.dtype)
            g_vec=unnormalize(g_vec_norm,self.x_bounds)

            if not check_feasibility(g_vec.cpu().detach().numpy().reshape(-1),initial_tl_df=self.initial_tl_df):
                is_feasible = False
                while not is_feasible:
                    g_vec_norm = self.sobol_engine.draw(1).to(dtype=self.dtype)
                    g_vec = unnormalize(g_vec_norm, self.x_bounds)
                    if check_feasibility(g_vec.cpu().detach().numpy().reshape(-1),initial_tl_df=self.initial_tl_df):
                        is_feasible = True

            routes_green_duration_vector=self.routes_green_time_extractor.get_routes_green_times(x_init=g_vec)
            routes_green_duration_vector=routes_green_duration_vector.cpu().detach().numpy().reshape(-1)
            df_gt["gt"]=routes_green_duration_vector

            fA_delay=self.fA_function.extract_route_delay_factor(x_init=g_vec)
            fA_delay=fA_delay.cpu().detach().numpy().reshape(-1)
            df_gt["fA_delay"]=fA_delay

            g_vec=g_vec.cpu().detach().numpy().reshape(-1)
            epoch_index=f"experiment_random_sample_{self.rs}"
            
            update_green_times(g_vec,self.additional_xml,self.tl_ids,self.initial_tl_df)

            args_list = [
                (
                    rep,
                    epoch_index,
                    self.sumo_simulator.cfg_file,
                    self.sumo_simulator.output_dir,
                    self.tl_ids,
                    self.corridors_df,
                    df_gt,
                    self.dsf
                )
                for rep in range(self.num_replications)
            ]

            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [executor.submit(run_single_simulation, *args) for args in args_list]
    
                results = [future.result() for future in futures]

            df=pd.concat(results,axis=0)
            df=df.groupby("route_id").agg({"route_average_traveltime":"mean","route_delay_factor":"mean"}).reset_index()
            gt_columns = [f"gt_{i}" for i in range(98)]

            df[gt_columns] = np.broadcast_to(
                g_vec.reshape(1, -1),
                (len(df), 98)
            )
            
            if total_df is None:
                total_df=df
            else:
                total_df=pd.concat([total_df,df],ignore_index=True)
            total_df.to_csv(f"{self.output_dir}experiment_df_progress_rs{self.rs}.csv")

        total_df.to_csv(f"{self.output_dir}experiment_df_rs{self.rs}.csv")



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



