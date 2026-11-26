#!/usr/bin/env python

import torch
import optuna
from datasets import Geoms
from dig.threedgraph.method import SphereNet, run
from dig.threedgraph.evaluation import ThreeDEvaluator

if __name__ == '__main__':

    dataset = Geoms()
    target_mol_type = 'MR'
    split_name = f"splits_{target_mol_type}.pt" if target_mol_type != None else "splits.pt"
    split_idx = torch.load(split_name)
    train_dataset, valid_dataset, test_dataset = dataset[split_idx['train']], dataset[split_idx['valid']], dataset[split_idx['test']]

    loss_func = torch.nn.L1Loss()
    evaluation = ThreeDEvaluator()
    run3d = run()

    device = torch.device('cuda:0')

    def objective(trial):
        # Architecture parameters
        # num_layers = trial.suggest_int("num_layers", 3, 6)
        num_layers = 4
        # hidden_channels = trial.suggest_categorical(
        #     "hidden_channels", [64, 128, 256]
        # )
        hidden_channels = 128
        # int_emb_size = trial.suggest_categorical(
        #     "int_emb_size", [32, 64, 128]
        # )
        int_emb_size = 64
        # num_spherical = trial.suggest_int("num_spherical", 2, 4)
        num_spherical = 3
        # num_radial = trial.suggest_int("num_radial", 4, 8)
        num_radial = 6
        cutoff = trial.suggest_float("cutoff", 3.0, 7.0)

        # Training parameters
        # learning_rate = trial.suggest_float(
        #     "learning_rate", 1e-5, 1e-3, log=True
        # )
        learning_rate = 0.0005
        # batch_size = trial.suggest_categorical(
        #     "batch_size", [8, 16, 32]
        # )
        batch_size = 16
        # weight_decay = trial.suggest_float(
        #     "weight_decay", 1e-8, 1e-4, log=True
        # )
        weight_decay = 0

        model = SphereNet(
            energy_and_force=False,
            cutoff=cutoff,
            num_layers=num_layers,
            hidden_channels=hidden_channels,
            out_channels=1,
            int_emb_size=int_emb_size,
            basis_emb_size_dist=8,
            basis_emb_size_angle=8,
            basis_emb_size_torsion=8,
            out_emb_channels=256,
            num_spherical=num_spherical,
            num_radial=num_radial,
            envelope_exponent=5,
            num_before_skip=1,
            num_after_skip=2,
            num_output_layers=3,
        )

        validation_loss = run3d.run(
            device,
            train_dataset,
            valid_dataset,
            test_dataset,
            model,
            loss_func,
            evaluation,
            epochs=10,  # use fewer epochs during the search
            batch_size=batch_size,
            vt_batch_size=batch_size,
            lr=learning_rate,
            lr_decay_factor=0.5,
            lr_decay_step_size=5,
            weight_decay=weight_decay,
            run_test=False,  # do not run test set during the hyperparameter search
            save_dir=f"optuna_runs/trial_{trial.number}",
            log_dir=f"optuna_runs/trial_{trial.number}",
        )

        return validation_loss

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=10)

    print("Best value:", study.best_value)
    print("Best parameters:")
    for name, value in study.best_params.items():
        print(f"  {name}: {value}")
