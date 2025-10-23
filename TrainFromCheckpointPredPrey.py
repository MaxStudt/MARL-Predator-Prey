from marllib import marl
from marllib.marl import ENV_REGISTRY, COOP_ENV_REGISTRY
from marllib.envs.base_env.predprey import MyMultiAgentEnv_MPC
import yaml

# 1) Env registrieren
ENV_REGISTRY["predprey"]      = MyMultiAgentEnv_MPC
COOP_ENV_REGISTRY["predprey"] = MyMultiAgentEnv_MPC

# 2) Config laden (für alles andere außer Training nicht nötig, aber schadet nicht)
with open("examples/config/algo_config/predprey.yaml") as f:
    exp_cfg = yaml.safe_load(f)

# 3) Env bauen
env = marl.make_env(
    environment_name="predprey",
    map_name="hunt",
    force_coop=True
)

# 4) Algo + Model
algo_args = exp_cfg["algo_args"]
mappo    = marl.algos.mappo("predprey", **algo_args)
model    = marl.build_model(env, mappo, {"core_arch":"mlp","encode_layer": "512-512-256-256"})

# 5) Nur rendern (kein Training)
mappo.render(
    env,
    model,
    restore_path={
        # No Obstacles No Collision Detection End2End
        #"model_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results End2End/Without Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_a87c1_00000_0_2025-08-31_21-49-51/checkpoint_000244/checkpoint-244",
        #"params_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results End2End/Without Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_a87c1_00000_0_2025-08-31_21-49-51/params.json",
        
        
        # No Obstacles No Collision Detection Shielding MPC
        #"model_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Shielding MPC/Without Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_a71a6_00000_0_2025-08-26_17-30-53/checkpoint_000244/checkpoint-244",
        #"params_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Shielding MPC/Without Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_a71a6_00000_0_2025-08-26_17-30-53/params.json",

        # No Obstacles No Collision Detection Guided MPC
        #"model_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Guided MPC/Without Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_e20b3_00000_0_2025-07-10_09-52-53/checkpoint_000245/checkpoint-245",
        #"params_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Guided MPC/Without Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_e20b3_00000_0_2025-07-10_09-52-53/params.json",

        # Obstacles No Collision Detection End2End
        #"model_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results End2End/With Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_f2236_00000_0_2025-09-01_14-55-33/checkpoint_000235/checkpoint-235",
        #"params_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results End2End/With Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_f2236_00000_0_2025-09-01_14-55-33/params.json",

        # Obstacles No Collision Detection Shielding MPC
        #"model_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Shielding MPC/With Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_f9082_00000_0_2025-08-14_14-34-08/checkpoint_000239/checkpoint-239",
        #"params_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Shielding MPC/With Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_f9082_00000_0_2025-08-14_14-34-08/params.json",
        
        # Obstacles No Collision Detection Guided MPC
        #"model_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Guided MPC/With Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_acb6b_00000_0_2025-07-31_11-49-39/checkpoint_000245/checkpoint-245",
        #"params_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Guided MPC/With Obstacles/No Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_acb6b_00000_0_2025-07-31_11-49-39/params.json",
        
        # Obstacles Collision Detection End2End
        #"model_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results End2End/With Obstacles/Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_60c90_00000_0_2025-07-30_16-35-02/checkpoint_000239/checkpoint-239",
        #"params_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results End2End/With Obstacles/Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_60c90_00000_0_2025-07-30_16-35-02/params.json",
        
        # Obstacles Collision Detection Shielding MPC
        #"model_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Shielding MPC/With Obstacles/Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_5e408_00000_0_2025-07-26_14-02-14/checkpoint_000239/checkpoint-239",
        #"params_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Shielding MPC/With Obstacles/Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_5e408_00000_0_2025-07-26_14-02-14/params.json",

        # Obstacles Collision Detection Guided MPC
        "model_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Guided MPC/With Obstacles/Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_092a4_00000_0_2025-07-24_10-34-38/checkpoint_000245/checkpoint-245",
        "params_path": "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Guided MPC/With Obstacles/Collision Detection/mappo_mlp_hunt/MAPPOTrainer_predprey_hunt_092a4_00000_0_2025-07-24_10-34-38/params.json",


        "render": True
    },
    num_workers=1,
    local_mode=True,
    share_policy="all",
    checkpoint_end=False
)

# blockiere jetzt, damit das Fenster offen bleibt:
#import matplotlib.pyplot as plt
#plt.show(block=True)
