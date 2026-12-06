import numpy as np
import os
import shutil
import traci
import pandas as pd
import xml.etree.ElementTree as ET
import time
from concurrent.futures import ProcessPoolExecutor


class CreationTrainingDataset():

    def __init__(self,
                 output_dir,
                 experiment_folder,
                 num_replications=5,
                 n_samples=10000,
                 seed=42):

        self.lengths_set=np.arange(start=100,stop=5100,step=100)
        self.p_length = np.where(
            self.lengths_set <= 2500, 4.0,
            np.where(
                self.lengths_set <= 4000, 2.0, 1.0
            )
        )

        self.p_length = self.p_length / self.p_length.sum()
        

        self.types_set=[
            "slow",
            "residential",
            "urban",
            "urban-default",
            "urban-arterial",
            "peri-urban",
            "fast-road",
            "expressway",
            "highway",
            "highway2"
        ]

        #self.demands_set=np.arange(100,1000,step=100)

        self.p_types=np.array([1.0]*10)
        self.p_types[3]=2.0
        self.p_types=self.p_types/self.p_types.sum()

        self.green_times_set=np.arange(10,80,step=5)

        self.output_dir=output_dir
        self.experiment_folder=experiment_folder

        self.num_replications=num_replications

        self.types_dict={
            "slow" : 5.56,
            "residential" : 8.33,
            "urban" : 11.11,
            "urban-default" : 13.89,
            "urban-arterial" : 16.67,
            "peri-urban" : 19.44,
            "fast-road" : 22.22,
            "expressway" : 27.78,
            "highway" : 33.33,
            "highway2" : 36.11
        }

        self.n_samples=n_samples

        np.random.seed(seed)

    def training_dataset_generation(self):
        total_df=None
        for i in range(self.n_samples):
            df=self.single_generation(i)
            if total_df is None:
                total_df=df
            else:
                total_df=pd.concat([total_df,df],ignore_index=True)
            total_df.to_csv(f"{self.output_dir}training_df_progress.csv")

        total_df.to_csv(f"{self.output_dir}training_df.csv")


    def single_generation(self,i,num_workers=5):
        print(f"---------Sample number {i}---------------")
        length=np.random.choice(a=self.lengths_set,p=self.p_length)
        type=np.random.choice(a=self.types_set,p=self.p_types)
        #demand=np.random.choice(self.demands_set)
        green_time=np.random.choice(self.green_times_set)

        os.chdir(f"./{self.experiment_folder}")
        tree = ET.parse("edges.edg.xml")
        root = tree.getroot()
        for edge in root.iter("edge"):
            edge_id=edge.attrib["id"]
            if edge_id=="01_":
                edge.attrib["type"]=type
        tree.write("edges.edg.xml")

        tree = ET.parse("nodes.nod.xml")
        root = tree.getroot()
        for node in root.iter("node"):
            node_id=node.attrib["id"]
            if node_id=="B":
                node.attrib["y"]=str(float(length))
            if node_id=="C":
                node.attrib["y"]=str(float(length+10000))
        tree.write("nodes.nod.xml")

        """
        tree = ET.parse("trips.trips.xml")
        root = tree.getroot()
        for flow in root.iter("flow"):
            flow.attrib["vehsPerHour"]=str(float(demand))
        tree.write("trips.trips.xml")
        """

        speed=self.types_dict[type]

        os.system(f"netconvert --node-files=nodes.nod.xml --edge-files=edges.edg.xml --type-files=types.typ.xml --output-file=toy1.net.xml")
        os.system(f"duarouter --net-file toy1.net.xml --trip-files trips.trips.xml --output-file toy1.rou.xml")
        os.chdir("..")
        #shutil.copy(f"{self.experiment_folder}toy1.net.xml", f'{self.output_dir}sample{i}_copy_net.xml')
        #shutil.copy(f"{self.experiment_folder}toy1.rou.xml", f'{self.output_dir}sample{i}_copy_rou.xml')

        tree = ET.parse(f"{self.experiment_folder}additional.xml")
        root = tree.getroot()
        for tl in root.iter("tlLogic"):
            tl_id = tl.attrib["id"]
            for ph in tl:   
                ph_state=ph.attrib["state"]
                if ph_state=="GG":
                    ph.attrib["duration"]=str(int(green_time))
                elif ph_state=="rr":
                    ph.attrib["duration"]=str(int(90-green_time-3))
                else:
                    ph.attrib["duration"]=str(int(3))
        tree.write(f"{self.experiment_folder}additional.xml")
        #shutil.copy(f"{self.experiment_folder}additional.xml", f'{self.output_dir}sample{i}_copy_additional.xml')

        epoch_index=f"sample"

        """
        args_list=[(
                    rep,
                    self.experiment_folder,
                    self.output_dir,
                    epoch_index) for rep in range(self.num_replications)]
        
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(run_single_simulation, *args) for args in args_list]
            for f in futures:
                f.result() 
        """ 

        for rep in range(self.num_replications):
            self.run_single_simulation(rep=rep,epoch_index=epoch_index)

            
            df_sim=pd.read_csv(f"{self.output_dir}{epoch_index}_{rep}_travel_times.csv")
            if rep==0:
                df_all=df_sim
            else:
                df_all=pd.concat([df_all,df_sim],axis=0,ignore_index=True)

        df_all=df_all.groupby("edge_id").agg({"sampledSeconds":"mean","average_traveltime":"mean","density":"mean","occupancy":"mean","timeLoss":"mean",
                                                "speed":"mean","departed":"mean","arrived":"mean","entered":"mean","left":"mean"}).reset_index()

        df_all["sample_id"]=i
        df_all["gt"]=green_time
        df_all["length"]=length
        df_all["ff_speed"]=speed

        df_all=df_all[df_all["edge_id"]=="01_"]

        return df_all




    def run_single_simulation(self,
                              rep,
                              epoch_index):
        #time.sleep(rep*2)
        started=False
        try:
            
            traci.start([
                        "sumo",
                        "-c", f"{self.experiment_folder}toy1.sumocfg",
                        "--verbose","--seed", f"{rep}",
                        "--output-prefix", f"{self.output_dir}{epoch_index}_{rep}_"
                    ],numRetries=600)

            started = True
            
            traci.trafficlight.setProgram("B", "1")
            program = traci.trafficlight.getAllProgramLogics("B")
            program_used=traci.trafficlight.getProgram("B")
            print(program)
            print(f"Program used : {program_used}")

            traci.simulationStep(3600)

        finally:
            if started:
                traci.close()


        df_sim = pd.read_xml(f"{self.experiment_folder}{self.output_dir}{epoch_index}_{rep}_travel_times.xml", 
                            iterparse = {"edge": ["id", "sampledSeconds", "traveltime", "overlapTraveltime", "density"
                                                , "laneDensity", "occupancy", "waitingTime", "timeLoss", "speed",
                                                "speedRelative", "departed", "arrived", "entered", "left", 
                                                "laneChangedFrom", "laneChangedTo"]}
                                                ).rename(columns={"id":"edge_id","traveltime":"average_traveltime"})
        if df_sim.edge_id.drop_duplicates().shape[0] != df_sim.edge_id.shape[0]:
            raise ValueError('This code asssumes there is  a single sampling time interval in the edge travel time xml file. If an edge id appears multiple times it is because there are multiple sampling intervals')

        df_sim.to_csv(f"{self.output_dir}{epoch_index}_{rep}_travel_times.csv", index=False)





    



