from modules.training_dataset_generation import CreationTrainingDataset
#from modules.training_dataset_generation.old_generation_training_dataset_2 import CreationTrainingDataset
def generate_training_dataset():
    output_dir="training_output/"
    experiment_folder="toy_experiment/"
    num_replications=5
    n_samples=10000
    training_dataset_creator=CreationTrainingDataset(
        output_dir=output_dir,
        experiment_folder=experiment_folder,
        num_replications=num_replications,
        n_samples=n_samples
    )

    training_dataset_creator.training_dataset_generation()



if __name__=="__main__":
    generate_training_dataset()
