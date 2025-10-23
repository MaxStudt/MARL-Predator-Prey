import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6;12.0"

import yaml
from marllib import marl
from marllib.marl import ENV_REGISTRY, COOP_ENV_REGISTRY
from marllib.envs.base_env.predprey import MyMultiAgentEnv_MPC
import time

# 1) Env registrieren
ENV_REGISTRY["predprey"]      = MyMultiAgentEnv_MPC
COOP_ENV_REGISTRY["predprey"] = MyMultiAgentEnv_MPC

# 2) Deine predprey.yaml laden (aus examples/)
with open("examples/config/algo_config/predprey.yaml") as f:  #hier liege ich fest wo die hyperparam_source = "predprey" liegt
    exp_cfg = yaml.safe_load(f)

print(exp_cfg)

######################################################################################
#Choose how the agent should be trained. This needs to be done in:
#  /home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/MARLlib/marllib/envs/base_env/config/predprey.yaml

#Agent_Configuration: 1 = Guided MPC 
#                     2 = End2End
#                     3 = Global Target point setting and MPC-based Tracking

#Obs_Spawn: 1 = Training with Obstacles
#           0 = No Obstacles 

#Crash_Detection: 1 = Episode Ends, after Collision with Obstacle or other Predator
#                 0 = Collision does not Effect Episode Lenght or Reward

with open("/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/MARLlib/marllib/envs/base_env/config/predprey.yaml") as f:
    cfg = yaml.safe_load(f)

# Yaml Keys auslesen:
Agent_Cfg = cfg["env_args"].get("Agent_Configuration")
Obs_Cfg = cfg["env_args"].get("Obst_Spawn")
Crash_Cfg = cfg["env_args"].get("Crash_Detection")
Tactics_Cfg = cfg["env_args"].get("HuntNearestPrey")
print("Agent_Cfg:", Agent_Cfg)
print("Obst_Cfg:", Obs_Cfg)
print("Crash_Cfg:", Crash_Cfg)
print("Tactics_Cfg:", Tactics_Cfg)

if Tactics_Cfg == 0:  # Learned Tactics will be used
    if Obs_Cfg == 1:
        Obs_Cfg_String = "/With Obstacles"
    else:
        Obs_Cfg_String = "/Without Obstacles"

    if Crash_Cfg == 1:
        Crash_Cfg_String = "/Collision Detection"
    else:
        Crash_Cfg_String = "/No Collision Detection"

    if Agent_Cfg == 1:
        local_dir = "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Guided MPC" + Obs_Cfg_String + Crash_Cfg_String
    elif Agent_Cfg == 2:
        local_dir = "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results End2End" + Obs_Cfg_String + Crash_Cfg_String
    elif Agent_Cfg == 3:
        local_dir = "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Global Target Point" + Obs_Cfg_String + Crash_Cfg_String
    elif Agent_Cfg == 4:
        local_dir = "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Shielding MPC" + Obs_Cfg_String + Crash_Cfg_String

else:
    local_dir = "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results HuntNearestPrey"
#####################################################################################


# 3) Env bauen
env = marl.make_env(
    environment_name="predprey",
    map_name="hunt",
    force_coop=True,
)


algo_args = exp_cfg.pop("algo_args")
# 4) Algo + Model initialisieren
#mappo = marl.algos.mappo("mpe")           # ohne hyperparam_source
mappo = marl.algos.mappo("predprey", **algo_args)

model = marl.build_model(env, mappo, {"core_arch": "mlp","fc_layer":2, "encode_layer": "512-512-256-256"})       #"core_arch": "mlp", "encode_layer": "512-256-256-128"

# 5) Training starten – hier übergibst du deine komplette Config
mappo.fit(
    env,
    model,
    config=exp_cfg,
    stop=exp_cfg.get("stop", {"timesteps_total": 1_000_000}),
    local_mode=False,  #False
    num_gpus=0,
    num_workers=20,
    share_policy='all',
    checkpoint_freq=25,
    local_dir=local_dir,    # Hier landen alle Unterordner
)


#pkill -f train_predprey.py

#Guided MPC:
    #Obstacles:
    #python -m tensorboard.main --logdir "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Guided MPC/With Obstacles/Collision Detection/mappo_mlp_hunt"
    #No Obsatcles
    #python -m tensorboard.main --logdir "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Guided MPC/Without Obstacles/No Collision Detection/mappo_mlp_hunt"

#End2End:
    #Obstacles:
    #python -m tensorboard.main --logdir "/home/ime/Max Studt/PredPreyMARLlib/Results End2End/Obstacles/mappo_mlp_hunt"
    #No Obstacles:
    #python -m tensorboard.main --logdir "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results End2End/With Obstacles/No Collision Detection/mappo_mlp_hunt"

#Global Target Point:
    #Obstacles:
    #python -m tensorboard.main --logdir "/home/ime/Max Studt/PredPreyMARLlib/Results Global Target Point/Obstacles/mappo_mlp_hunt"
    #No Obstacles:
    #python -m tensorboard.main --logdir "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/Results Shielding MPC/With Obstacles/No Collision Detection/mappo_mlp_hunt"

