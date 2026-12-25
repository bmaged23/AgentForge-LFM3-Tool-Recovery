# Experiment scripts

Start from [data](data), then [training](training) and [evaluation](evaluation). The [Kaggle workers](kaggle) orchestrate these stages and export the final model. Run from the repository root with the package installed.

The historical M6, M7 and M8 names refer to supervised, preference and reinforcement learning stages. The public scripts preserve those identifiers to match the run reports. Workers require the original private bundles. New bundles should retain the directory structure under scripts. The launchers also search the flat scripts directory in older bundles.

The frozen evaluation checksums include specific files under src/agentforge. Keep those paths and contents unchanged when replaying the published run.
