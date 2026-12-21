from botorch.acquisition import qLogExpectedImprovement
from torch.quasirandom import SobolEngine
import numpy as np
import pandas as pd
import torch
from botorch.sampling.stochastic_samplers import StochasticSampler
from botorch.utils.transforms import unnormalize,normalize
from botorch import fit_gpytorch_mll
from botorch.acquisition.analytic import LogExpectedImprovement
from modules.sumo import check_feasibility
from modules.sumo import ErrorFunctionRouteVersion,create_initial_tl_df
from .acquisition_function_optimization import optimize_acqf_and_get_observation
from modules.msr import raasp_ic_generator
from botorch.generation.sampling import BoltzmannSampling
import traceback
from modules.gp import UpdatedFAFunctionLinearRegresion,InitaliseGPModel
from scipy.stats import spearmanr,pearsonr

class BOLoop():
    def __init__(self,
                 niter,
                 init_df,
                 output_dir,
                 bounds,
                 objective_function,
                 dtype,
                 x_dim,
                 batch_size,
                 raw_samples,
                 device,
                 initial_tl_df,
                 gp_initializer,
                 fA_function=None,
                 num_restarts_opti=5,
                 df_gt=None,
                 RAASP_sampler=None,
                 ):
        
        self.niter=niter
        self.init_df=init_df
        self.output_dir=output_dir
        self.bounds=bounds
        self.objective_function=objective_function
        self.dtype=dtype
        self.x_dim=x_dim
        self.batch_size=batch_size
        self.raw_samples=raw_samples
        self.num_restarts_opti=num_restarts_opti
        self.device=device
        self.initial_tl_df=initial_tl_df
        self.RAASP_sampler=RAASP_sampler
        self.gp_initializer=gp_initializer
        self.fA_function=fA_function
        self.df_gt=df_gt.sort_values(by="route_id")
    

    def run_loop(self,
                 version,
                 annotation,
                 rs,
                 num_replications,
                 kernel_name="MaternKernel",
                 mean_name="ConstantMean",
                 demand_scaling_factor=None,
                 initial_length_scale_value=0.6931,
                 mean_hyperparameters=False,
                 decreasing_weight=False,
                 residual_GP=False,
                 decreasing_weight_mhp=False
                 ):

        best_value = []
        hyperparams_dict={
            "raw_lengthscale":[],
            "lengthscale":[],
            "raw_amplitude":[],
            "amplitude":[],
            "noise":[],
            "raw_noise":[],
            "constant_mean":[],
            "fA_lengthscale":[],
            "raw_fA_lengthscale":[],
            "alpha":[],
            "beta":[],
            "raw_alpha":[],
            "raw_dw":[],
            "dw":[],
            "spearman":[],
            "pearson":[]
        }

        if self.RAASP_sampler:
            self.RAASP_sampler.seed=rs

        for i in range(self.niter):
            df = self.init_df if i == 0 else df
            n_obs = df.shape[0]
            train_X= torch.tensor(df[[f"gt_{i}" for i in range(self.x_dim)]].values.copy())
            train_X_norm = normalize(train_X,self.bounds)
            train_X_norm=train_X_norm.to(self.dtype)
            train_Y = -torch.tensor(df[["loss_estimate"]].values.copy())
            train_Y=train_Y.to(self.dtype)

            Y_train_mean=train_Y.mean(dim=0).item()
            Y_train_std=train_Y.std(dim=0).item()

            if self.fA_function is not None:
                fA_values=self.fA_function.fA(train_X)
                fA_train_mean=fA_values.mean(dim=0).item()
                fA_train_std=fA_values.std(dim=0).item()

            if residual_GP:
                y_obvs=torch.tensor(df[["loss_estimate"]].values.copy())
                residuals=y_obvs-fA_values
                residual_gp_initializer=InitaliseGPModel(x_bounds=self.bounds,nu=2.5)
                residual_gp_model, residual_gp_mll = residual_gp_initializer.initialize_gp_model(train_X=train_X_norm,
                                                                                            train_Y=residuals,
                                                                                            initial_length_scale_value=0.6931,
                                                                                            kernel_name="MaternKernel",
                                                                                            mean_name="ConstantMean",
                                                                                            )
                fit_gpytorch_mll(residual_gp_mll)
                net_xml="Ingolstadt Network/ingolstadt.net.xml"
                additional_xml_gt="./Ingolstadt Network/additional_gt.xml"
                initial_tl_df=create_initial_tl_df(additional_xml_gt)
                initial_tl_df=initial_tl_df.sort_values(by=["tl","state"])
                dtype=torch.double
                corrected_fA_function=UpdatedFAFunctionLinearRegresion(df_gt=self.df_gt,
                                                            initial_tl_df=initial_tl_df,
                                                            net_file=net_xml,
                                                            dtype=dtype,
                                                            residual_GP=True,
                                                            residual_gp_model=residual_gp_model,
                                                            bounds=self.bounds)
                
                self.gp_initializer=InitaliseGPModel(x_bounds=self.bounds,fA_function=corrected_fA_function,nu=2.5)

                fA_values=corrected_fA_function.fA(train_X)
                fA_train_mean=fA_values.mean(dim=0).item()
                fA_train_std=fA_values.std(dim=0).item()

                

            best_y,best_y_index = torch.max(train_Y,dim=0)
            best_y=best_y.item()
            best_y_index=best_y_index.item()

            top_df=df.copy()
            n_obs=len(top_df)
            top_df=top_df.nsmallest(int(np.ceil((5/100)*n_obs)),columns="loss_estimate")
            top_x=torch.tensor(top_df[[f"gt_{i}" for i in range(self.x_dim)]].values.copy())
            top_x_norm=normalize(top_x,self.bounds)

            best_value.append(best_y)

            print(f"##### best_value={best_y} #####")
            print(f"Shape of train_X_norm is {train_X_norm.shape}")
            spearman,_=spearmanr(df["loss_estimate"].values.copy(),fA_values.cpu().detach().numpy().reshape(-1))
            pearson,_=pearsonr(df["loss_estimate"].values.copy(),fA_values.cpu().detach().numpy().reshape(-1))
            #weight=max(0.0, 1.0 - (i / self.niter))
            #weight=np.clip(pearson-0.1,0,1)
            weight=np.clip(spearman-0.1,0,1)
            hyperparams_dict["spearman"].append(spearman)
            hyperparams_dict["pearson"].append(pearson)
            gp_model, gp_mll = self.gp_initializer.initialize_gp_model(train_X=train_X_norm,
                                                                       train_Y=train_Y,
                                                                       initial_length_scale_value=initial_length_scale_value,
                                                                       kernel_name=kernel_name,
                                                                       mean_name=mean_name,
                                                                       Y_train_mean=Y_train_mean,
                                                                       Y_train_std=Y_train_std,
                                                                       fA_train_mean=fA_train_mean,
                                                                       fA_train_std=fA_train_std,
                                                                       mean_hyperparameters=mean_hyperparameters,
                                                                       decreasing_weight=decreasing_weight,
                                                                       weight=weight,
                                                                       decreasing_weight_mhp=decreasing_weight_mhp)
            if i==0:
                hyperparams_dict["raw_lengthscale"].append(gp_model.covar_module.base_kernel.raw_lengthscale)
                hyperparams_dict["lengthscale"].append(gp_model.covar_module.base_kernel.lengthscale)
                hyperparams_dict["amplitude"].append(gp_model.covar_module.outputscale)
                hyperparams_dict["raw_amplitude"].append(gp_model.covar_module.raw_outputscale)
                hyperparams_dict["noise"].append(gp_model.likelihood.noise)
                hyperparams_dict["raw_noise"].append(gp_model.likelihood.noise_covar.raw_noise)
                if "linear" not in mean_name:
                    hyperparams_dict["constant_mean"].append(gp_model.mean_module.constant)
                if (kernel_name!="RBF") and (kernel_name!="MaternKernel") and (not "only" in kernel_name):
                    hyperparams_dict["fA_lengthscale"].append(gp_model.covar_module.base_kernel.fA_lengthscale)
                    hyperparams_dict["raw_fA_lengthscale"].append(gp_model.covar_module.base_kernel.raw_fA_lengthscale)
                if mean_name=="linear_regression":
                    if mean_hyperparameters:
                        hyperparams_dict["raw_alpha"].append(gp_model.mean_module.raw_alpha)
                        hyperparams_dict["alpha"].append(gp_model.mean_module.alpha)
                        hyperparams_dict["beta"].append(gp_model.mean_module.raw_beta)
                    
                    if decreasing_weight_mhp:
                        hyperparams_dict["raw_dw"].append(gp_model.mean_module.raw_dw)
                        hyperparams_dict["dw"].append(gp_model.mean_module.dw)
            try:
                fit_gpytorch_mll(gp_mll)
                hyperparams_dict["raw_lengthscale"].append(gp_model.covar_module.base_kernel.raw_lengthscale)
                hyperparams_dict["lengthscale"].append(gp_model.covar_module.base_kernel.lengthscale)
                hyperparams_dict["amplitude"].append(gp_model.covar_module.outputscale)
                hyperparams_dict["raw_amplitude"].append(gp_model.covar_module.raw_outputscale)
                hyperparams_dict["noise"].append(gp_model.likelihood.noise)
                hyperparams_dict["raw_noise"].append(gp_model.likelihood.noise_covar.raw_noise)
                if "linear" not in mean_name:
                    hyperparams_dict["constant_mean"].append(gp_model.mean_module.constant)
                if (kernel_name!="RBF") and (kernel_name!="MaternKernel") and (not "only" in kernel_name):
                    hyperparams_dict["fA_lengthscale"].append(gp_model.covar_module.base_kernel.fA_lengthscale)
                    hyperparams_dict["raw_fA_lengthscale"].append(gp_model.covar_module.base_kernel.raw_fA_lengthscale)
                if mean_name=="linear_regression":
                    if mean_hyperparameters:
                        hyperparams_dict["raw_alpha"].append(gp_model.mean_module.raw_alpha)
                        hyperparams_dict["alpha"].append(gp_model.mean_module.alpha)
                        hyperparams_dict["beta"].append(gp_model.mean_module.raw_beta)
                    if decreasing_weight_mhp:
                        hyperparams_dict["raw_dw"].append(gp_model.mean_module.raw_dw)
                        hyperparams_dict["dw"].append(gp_model.mean_module.dw)
                
                
            except Exception as e:
                print("\n--- GP DIAGNOSTICS ---")

                print("train_X shape:", train_X_norm.shape)
                print("train_Y shape:", train_Y.shape)

                print("X dtype:", train_X_norm.dtype)
                print("Y dtype:", train_Y.dtype)

                print("X NaN:", torch.isnan(train_X_norm).any())
                print("Y NaN:", torch.isnan(train_Y).any())

                print("X Inf:", torch.isinf(train_X_norm).any())
                print("Y Inf:", torch.isinf(train_Y).any())

                print("Y mean:", train_Y.mean().item())
                print("Y std:", train_Y.std().item())

                print("Unique X:", torch.unique(train_X_norm, dim=0).shape[0])

                print("Fitting failed:")
                print(type(e).__name__, str(e))
                
                traceback.print_exc()
                raise RuntimeError("Could not fit the GP model") from e

            epoch_index=f"BO_iter_{i}_{version}_{kernel_name}_{mean_name}_{annotation}_restart{rs}"



            if version=="VANILLA":

                EI = LogExpectedImprovement(gp_model, best_f=best_y, maximize=True)
                new_x = optimize_acqf_and_get_observation(acq_func=EI,
                                                        bounds=self.bounds,
                                                        batch_size=self.batch_size,
                                                        device=self.device,
                                                        dtype=self.dtype,
                                                        raw_samples=self.raw_samples,
                                                        num_restarts_opti=self.num_restarts_opti
                                                        )

            elif version=="MSR":

                EI = LogExpectedImprovement(gp_model, best_f=best_y, maximize=True)
                botlzmann_sampler=BoltzmannSampling(acq_func=EI)

                new_x = optimize_acqf_and_get_observation(acq_func=EI,
                                                        bounds=self.bounds,
                                                        batch_size=self.batch_size,
                                                        device=self.device,
                                                        dtype=self.dtype,
                                                        num_restarts_opti=self.num_restarts_opti,
                                                        raasp_sampler=self.RAASP_sampler,
                                                        top_x=top_x_norm,
                                                        raw_samples=self.raw_samples,
                                                        i=i,
                                                        rs=rs,
                                                        MSR=True,
                                                        botlzmann_sampler=botlzmann_sampler
                                                        )

        
            print("------------------------------")
            print(new_x)
            print("------------------------------")


            if not check_feasibility(new_x.cpu().detach().numpy().reshape(-1),initial_tl_df=self.initial_tl_df):
                print('*** BO optimal point is not feasible, replacing w/ a randomly sampled point')
                is_feasible = False
                sobol = SobolEngine(self.x_dim, scramble=True,seed=rs)
                while not is_feasible:
                    x1 = sobol.draw(1).to(dtype=self.dtype)
                    new_x = unnormalize(x1, self.bounds)
                    if check_feasibility(new_x.cpu().detach().numpy().reshape(-1),initial_tl_df=self.initial_tl_df):
                        is_feasible = True                        
            
            train_new_x=new_x.cpu().detach().numpy().reshape(-1)

            new_obj,n_covered_routes = self.objective_function.compute_error(train_new_x,epoch_index=epoch_index,num_replications=num_replications,demand_scaling_factor=demand_scaling_factor)

            new_row=pd.DataFrame(np.append(train_new_x,[new_obj,n_covered_routes,i]).reshape(1,-1),columns=[f"gt_{i}" for i in range(self.x_dim)]+["loss_estimate","n_covered_routes","iter"])
        
            df = pd.concat([df, new_row], axis=0, ignore_index=True)
        
        
        # print outputs
        # if kernel_name == 'custom_Matern': 
        #     df.to_csv(f'{OUTPUT_DIR}df_custom_restart{rs}.csv', index=None)    
        # if kernel_name == 'Matern_default_v1':
        #     df.to_csv(f'{OUTPUT_DIR}df_default_restart{rs}.csv', index=None)    
        # if kernel_name == 'custom_Matern_v2':

        #df.to_csv(f'{self.output_dir}BO_df_{version}_{annotation}_restart{rs}.csv', index=None)
        df.to_csv(f'final_BO_output/BO_df_{version}_{kernel_name}_{mean_name}_{annotation}_restart{rs}.csv', index=None)
        torch.save(hyperparams_dict,f'./hp_logs/hp_dict_{version}_{kernel_name}_{mean_name}_{annotation}_restart{rs}.pt')
        print("DF OUTPUT GENERATED")