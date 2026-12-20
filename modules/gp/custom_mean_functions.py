from botorch.utils.transforms import unnormalize
import torch
from gpytorch.means.mean import Mean
from gpytorch.means import ConstantMean


class CustomMean(Mean):
    def __init__(self,
                 bounds,
                 fa_function,
                 Y_train_mean=None,
                 Y_train_std=None,
                 fA_train_mean=None,
                 fA_train_std=None,
                 mean_hyperparameters=False,
                 decreasing_weight=False,
                 decreasing_weight_mhp=False,
                 raw_alpha=0,
                 raw_beta=0,
                 weight=1,
                 raw_dw=0,
                  **kwargs):

        super().__init__()
        self.bounds=bounds
        self.fa_function=fa_function
        self.Y_train_mean=Y_train_mean
        self.Y_train_std=Y_train_std
        self.mean_hyperparameters=mean_hyperparameters
        self.decreasing_weight=decreasing_weight
        self.constant_mean = ConstantMean()
        self.constant_mean.initialize(
            constant=torch.tensor([0.0], dtype=torch.double)
        )

        self.decreasing_weight_mhp=decreasing_weight_mhp

        if self.mean_hyperparameters:
            self.register_parameter("raw_alpha",torch.nn.Parameter(torch.tensor([raw_alpha],dtype=torch.double)))
            self.register_parameter(
                name="raw_beta",
                parameter=torch.nn.Parameter(torch.tensor([raw_beta],dtype=torch.double))
            )

        if self.decreasing_weight_mhp:
            self.register_parameter("raw_dw",torch.nn.Parameter(torch.tensor([raw_dw],dtype=torch.double)))


        self.weight=weight

        self.fA_train_mean=fA_train_mean
        self.fA_train_std=fA_train_std
    
    @property
    def alpha(self):
        if self.mean_hyperparameters:
            return torch.nn.functional.sigmoid(self.raw_alpha)
            #return torch.nn.functional.softplus(self.raw_alpha)
        else:
            return

    @property
    def dw(self):
        if self.decreasing_weight_mhp:
            return torch.nn.functional.sigmoid(self.raw_dw)
            
    def forward(self, x):
        x=unnormalize(x,self.bounds)
        x=x.to(torch.double)
        fA = self.fa_function.fA(x)
        fA=-fA
        fA_train_mean=-self.fA_train_mean
        fA = fA.to(torch.double)
        #fA=(fA-self.Y_train_mean)/(self.Y_train_std)
        fA=(fA-fA_train_mean)/(self.fA_train_std)
        fA=fA.squeeze(-1) 
        if self.mean_hyperparameters:
            return self.alpha*fA+self.raw_beta
        elif self.decreasing_weight:
            if self.decreasing_weight_mhp:
                return self.dw*fA+(1-self.dw)*self.constant_mean(x)
            else:
                return self.weight*fA+(1-self.weight)*self.constant_mean(x)
        else:
            return fA