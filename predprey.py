import numpy as np
import gym
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import casadi as ca
import time
from gym.spaces import Dict as GymDict, Box, Discrete
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from Animation_MPC import update_live_plot_MPC
from Animation_End2End import update_live_plot_End2End
from Animation_ShieldingMPC import update_live_plot_ShieldingMPC
from Animation_MPCPaper import update_live_plot_MPCPaper
from Animation_End2EndPaper import update_live_plot_End2EndPaper
from Animation_ShieldingMPCPaper import update_live_plot_ShieldingMPCPaper
from marllib.marl import ENV_REGISTRY, COOP_ENV_REGISTRY
import time

def identity_mapping(agent_id):
    return agent_id

class MyMultiAgentEnv_MPC(MultiAgentEnv):
    def __init__(self, env_config):
        super().__init__()
        

        #np.random.seed(0)  #-> immer wieder neu randomized   seeds[0,42,123,2024,9999]

        # 1) map_name auslesen und validieren
        map_name = env_config.get("map_name")
       
        if map_name != "hunt":
            raise ValueError(f"Unbekannte Karte: {map_name}")
        # Entferne den Key, damit er später nicht stört
        env_config.pop("map_name", None)
        env_config["map_name"] = map_name

        # 2) Agent Configuration: 1 = Guided MPC, 2 = End2End, 3 = Global Target Point Setting with MPC Tracking
        self.Agent_Configuration = env_config.get("Agent_Configuration")

        # Episode ending after collision, Yes (TRUE) or No(False)
        if env_config.get("Crash_Detection") == 1:
            self.Crash_Detection = True
        else:
            self.Crash_Detection = False

        # Learned or simple tactic ?
        if env_config.get("HuntNearestPrey") == 1:
            self.HuntNearestPrey = True
        else:
            self.HuntNearestPrey = False
        
        
        # 2) Welt-Parameter
        self.world_size = 40
        self.world_radius = self.world_size / 2
        ### Obstacle Spawn ########################################################################################
        self.Obstacle_size = 2
        self.num_Obstacles = 3

        if env_config.get("Obst_Spawn") == 1:
            self.ObstacleSpawn = True
            self.num_spawned_obstacles = self.num_Obstacles
        else:
            self.ObstacleSpawn = False
            self.num_spawned_obstacles = 0
        ###########################################################################################################   

        # 3) Agenten-Anzahl und Zähler
        self.num_predators = env_config.get("num_predators", 2)
        self.num_preys     = env_config.get("num_preys", 3)
        self.step_counter  = 0
        self.total_environment_step_counter = 0
        self.dones_counter = 0
        self.done_episode_counter = 0
        self.PredPred_Collision_cnt = 0
        self.PredObs_Collision_cnt = 0
        self.PredPred_Collision = False
        self.PredObs_Collision = False
        self.InfeasibleSolution = False
        self.CatchedNotall = 0
        self.CatchedAll = 0
        self.TotalCollision_cnt = 0

        # 4) Agenten-IDs
        # Hier bauen wir eine Liste agent_1, agent_2, ..., agent_n
        self.agents = self.possible_agents = [
            f"agent_{i+1}" for i in range(self.num_predators)
        ]

        # 5) Bewegungsparameter
        self.max_acc      = env_config.get("max_acc", 0.75)         # Für Predators
        self.v_max        = env_config.get("v_max", 1.5)           # Für Predators
        self.prey_max_acc = env_config.get("prey_max_acc", 0.75)   # Für Preys 
        self.prey_v_max   = env_config.get("prey_v_max", 2.5)      # Für Preys

        # 6) Beobachtungsraum definieren
        num_states = 4                    # pos_x, pos_y, vel_x, vel_y
        num_actions = 2                   # prev_action (ohne prey idx)
        other_pred_features = 4           # rel. pos + vel
        num_information_about_preys = 4   # Alive Flag, dx, dy, Speed Norm  
        num_observations_obs = 2          # x,y Position of all obstacles 


        obs_dim = (
                    1*num_states +                                           # Own States -> 4       
                    1*num_actions +                                          # Own Action -> 2  
                    (self.num_predators - 1)*num_actions +                   # Actions of all other agents 
                    (self.num_predators - 1)*num_states  +                   # Own States Relative to the States of the other agents
                    self.num_preys * num_information_about_preys +           # Number of observations of all preys in total
                    self.num_spawned_obstacles * num_observations_obs        # x,y Postion * Number of Obstacles
                    )

        #self.observation_space = GymDict({    # Neu auskommentiert
        #    "obs": Box(
        #        low=-55.0,
        #        high=55.0,
        #        shape=(obs_dim,),
        #        dtype=np.float32
        #    )
        #})

        ################# neu hinzugefügt, für centralized critc
        local_obs_space = Box(low=-55.0, high=55.0, shape=(obs_dim,), dtype=np.float32)
        global_state_dim = self.num_predators * obs_dim  # oder insgesamt (Raubtier + Beute)
        global_state_space = Box(low=-55.0, high=55.0, shape=(global_state_dim,), dtype=np.float32)
        #opponent_action = Box(low=0, high=self.num_preys, shape=(3,), dtype=np.float32)

        self.observation_space = GymDict({
            "obs": local_obs_space,
            "state": global_state_space     # wenn man gobal_state_flag auf True setzt
            #"opponent_actions": opponent_action
        })
        #################

        # 7) Aktionsraum in Abhängigkeit von Agent Configuration
        if self.Agent_Configuration == 1:           # Guided MPC
            self.action_space = GymDict({
                "target_point": Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32),
                "Prey_idx": Discrete(self.num_preys)
            })
            print("Guided MPC Training Starts...")
            time.sleep(5)

        elif self.Agent_Configuration == 2:         # End2End
            self.action_space = GymDict({
                "accel": Box(low=-self.max_acc, high=self.max_acc, shape=(2,), dtype=np.float32),
            })
            print("End2End Training Starts...")
            time.sleep(5)

        elif self.Agent_Configuration == 3:         # Global Target point with MPC tracking
            self.action_space = GymDict({
                "target_point": Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32),
            })
            print("Global Target Point Setting Training Starts...")
            time.sleep(5)
        
        elif self.Agent_Configuration == 4:         # Shielding MPC
            self.action_space = GymDict({
                "accel": Box(low=-self.max_acc, high=self.max_acc, shape=(2,), dtype=np.float32),
            })
            print("Shielding MPC Training Starts...")
            time.sleep(5)


        ### MPC Definitions #######################################################################################
        self.Slack = True
        self.testMPC = False
        self.N = 5
        self.dt = 1.0
        self.nx = 4  # Zustand: [pos_x, pos_y, vel_x, vel_y]
        self.nu = 2  # Steuerung: [acc_x, acc_y]
        self.Q = np.diag([100, 100])
        self.R = np.diag([0.01, 0.01])

        self.safe_distance = 2

        # Double Integrator Model
        self.A = np.array([[1, 0, self.dt, 0],
                   [0, 1, 0, self.dt],
                   [0, 0, 1, 0],
                   [0, 0, 0, 1]])
        self.B = np.array([[0.5*self.dt**2, 0],
                   [0, 0.5*self.dt**2],
                   [self.dt, 0],
                   [0, self.dt]])
        self.infeasible_count = 0
        ###########################################################################################################
 

        ### Live Plot #############################################################################################
        self.episode_obs = {agent_id: [] for agent_id in self.agents}
        self.episode_actions = {agent_id: [] for agent_id in self.agents}
        
       
        self.fig, self.ax = plt.subplots()
        self.ax.set_xlim(-self.world_radius, self.world_radius)
        self.ax.set_ylim(-self.world_radius, self.world_radius)
        self.lion_img = mpimg.imread("/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/LoeweIcon.png")
        self.antelope_img = mpimg.imread("/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/AntilopeIcon.png")
        self.predator_scatter, = self.ax.plot([], [], "ro", label="Predators", alpha=0)
        self.prey_scatter, = self.ax.plot([], [], "go", label="Preys", alpha=0)
        self.target_scatter, = self.ax.plot([], [], "bo", label="Target Points")
        self.predator_lines = [self.ax.plot([], [], "r--")[0] for _ in range(self.num_predators)]
        self.predator_imgs = [self.ax.imshow(self.lion_img, extent=[0, 1, 0, 1]) for _ in range(self.num_predators)]
        self.prey_imgs = [self.ax.imshow(self.antelope_img, extent=[0, 1, 0, 1]) for _ in range(self.num_preys)]
        plt.ion()
        ############################################################################################################


    def get_env_info(self):
        return {
            "num_agents": len(self.agents),
            "n_agents": len(self.agents),
            "agent_ids": self.agents,
            "space_obs": self.observation_space,
            "space_act": self.action_space,
            "episode_limit": 400,    # ← hier das Maximum an Steps pro Episode
            "mask_flag":               False,
            "global_state_flag":       True,
            "opp_action_in_cc":        False,
            "agent_level_batch_update": False,
            "policy_mapping_info": {
                "hunt": {
                    # Liste der Policy-IDs (hier pro Agent eine eigene)
                    "policy_ids": self.agents,
                    # Mapping-Funktion: Identity → jede agent_id erhält ihre eigene Policy
                    "mapping_func": identity_mapping,
                    # Team-Prefixes, um jede agent_id in genau eine Gruppe zu packen
                    "team_prefix": tuple(self.agents),
                    # Flag für pro-Agent-Policy (jede Agent erhält ihre eigene Policy)
                    "one_agent_one_policy": False,
                    # Flag gegen vollständiges Sharing aller Agenten
                    "all_agents_one_policy": True,
                    "share_policy": all
                }
            }
        }


    
    def solve_mpc(self, x0, target, p_other, N):
    
        #Löst ein MPC-Problem für einen Doppelintegrator mit folgenden zusätzlichen Constraints:
        #1. Die Position [x,y] muss innerhalb eines Kreises bleiben, d.h. ||[x,y]|| <= world_radius.
        #2. Die prädizierte Trajektorie des aktuellen Predators muss einen Mindestabstand von 2 m (safe_distance) zur Position des anderen Predators einhalten.
        
        #x0: aktueller Zustand (4D: [pos_x, pos_y, vel_x, vel_y])
        #target: gewünschter Zielpunkt (2D) – soll als Endposition erreicht werden.
        #p_other: aktuelle Position des anderen Predators (2D)
        #N: Optimierungshorizont (5 Schritte)
        
        # Diskrete Dynamik: x[k+1] = A*x[k] + B*u[k]
        
        # CasADi-Symbole für die Entscheidungsvariablen
        U = ca.SX.sym('U', self.nu, N)       # Steuerung über den Horizont
        X = ca.SX.sym('X', self.nx, N+1)     # Zustandsfolge
        
        # Parameter: Anfangszustand, Zielpunkt und die Position des anderen Predators
        x_init = ca.SX.sym('x_init', self.nx)
        target_sym = ca.SX.sym('target', 2)
        p_other_sym = ca.SX.sym('p_other', 2)
        
        # Kostenfunktion: Minimiert Positionsfehler (nur Position wird betrachtet) + Steuerungsaufwand
        cost = 0
        g = []
        
        # Constraint: Anfangszustand
        g.append(X[:, 0] - x_init)
        
        for k in range(N):
            # Dynamik-Constraint: X[:,k+1] = A*X[:,k] + B*U[:,k]
            g.append(X[:, k+1] - (ca.mtimes(self.A, X[:, k]) + ca.mtimes(self.B, U[:, k])))
            # Laufende Kosten (Positionsabweichung + Steuerungskosten)
            pos_error = X[0:2, k] - target_sym
            cost += ca.mtimes([pos_error.T, self.Q, pos_error]) + ca.mtimes([U[:, k].T, self.R, U[:, k]])
        
        # Terminalkosten: Letzter Positionsfehler
        pos_error = X[0:2, N] - target_sym
        cost += ca.mtimes([pos_error.T, self.Q, pos_error])

        g_orig = ca.vertcat(*g)
        
        # --- Zusätzliche nichtlineare Constraints ---
        # (a) Positions-Constraint: Die Position muss innerhalb des Kreises bleiben.
        g_pos = []
        for k in range(N+1):
            # Constraint: world_radius^2 - (X[0,k]^2 + X[1,k]^2) >= 0
            g_pos.append(self.world_radius**2 - (X[0, k]**2 + X[1, k]**2))
        g_pos = ca.vertcat(*g_pos)
        
        # (b) Separation-Constraint: Abstand zum anderen Predator >= safe_distance (2 m)
        g_sep = []
        for k in range(N+1):
            # Constraint: (X[0,k] - p_other[0])^2 + (X[1,k] - p_other[1])^2 - safe_distance^2 >= 0
            g_sep.append((X[0, k] - p_other_sym[0])**2 + (X[1, k] - p_other_sym[1])**2 - self.safe_distance**2)
        g_sep = ca.vertcat(*g_sep)

        
        # (c) Obstacle-Constraint: Falls Hindernisse aktiviert sind, muss der Abstand zu jedem Hindernis mindestens 1 m (Obstacle-Radius) betragen.
        if self.ObstacleSpawn:
            g_obs_list = []
            # Gehe über alle Hindernisse und alle Zeitschritte
            for m in range(self.num_Obstacles):
                # Annahme: self.Obstacle_positions[m] enthält [x,y] des Hindernisses
                for k in range(N+1):
                    g_obs_list.append((X[0, k] - self.Obstacle_positions[m, 0])**2 +
                                    (X[1, k] - self.Obstacle_positions[m, 1])**2 - (2.0)**2)
            if len(g_obs_list) > 0:
                g_obs = ca.vertcat(*g_obs_list)
                # Fasse alle Constraints zusammen
                g_total = ca.vertcat(g_orig, g_pos, g_sep, g_obs)
            else:
                g_total = ca.vertcat(g_orig, g_pos, g_sep)
        else:
            g_total = ca.vertcat(g_orig, g_pos, g_sep)

        # Fasse die ursprünglichen Gleichheits-Constraints und die zusätzlichen Ungleichheits-Constraints zusammen
        #g_orig = ca.vertcat(*g)  # Diese sollen exakt 0 sein (dynamik und Anfangszustand)
        #g_total = ca.vertcat(g_orig, g_pos, g_sep)
        
        # Entscheidungsvariablen
        opt_vars = ca.vertcat(ca.reshape(U, -1, 1), ca.reshape(X, -1, 1))
        # Parameter: x_init, target_sym, p_other_sym
        p = ca.vertcat(x_init, target_sym, p_other_sym)
        
        nlp = {'f': cost, 'x': opt_vars, 'g': g_total, 'p': p}
        
        opts = {"ipopt.print_level": 0, "print_time": 0}
        solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        
        # Parameterwerte: x0 (4D), target (2D) und p_other (2D)
        p_val = np.concatenate((x0, target, p_other))
        
        # Initial Guess: Setze alle Steuerungen und Zustände auf 0
        U0 = np.zeros((self.nu, N))
        X0 = np.tile(x0.reshape(-1, 1), (1, N+1))
        init_guess = np.concatenate((U0.reshape(-1, 1), X0.reshape(-1, 1)), axis=0)
        
        # --- Setze direkte Box-Bounds für U und X ---
        # Für U: Jeder Eintrag zwischen -1 und 1
        lbx_U = np.full((self.nu * N,), -self.max_acc) #1 statt 0.8
        ubx_U = np.full((self.nu * N,), self.max_acc)
        # Für X: Für Positionen unbeschränkt, für Geschwindigkeiten zwischen -5 und 5.
        lbx_X = []
        ubx_X = []
        for k in range(N+1):
            lbx_X.extend([-ca.inf, -ca.inf])  # Positionen
            ubx_X.extend([ca.inf, ca.inf])
            lbx_X.extend([-self.v_max, -self.v_max])         #5 statt 4   # Geschwindigkeiten
            ubx_X.extend([self.v_max, self.v_max])
        lbx_X = np.array(lbx_X)
        ubx_X = np.array(ubx_X)
        lbx = np.concatenate([lbx_U, lbx_X])
        ubx = np.concatenate([ubx_U, ubx_X])
        
        # Für die ursprünglichen Constraints (g_orig): Gleichheitsbedingungen (0)
        lbg_orig = np.zeros(g_orig.shape)
        ubg_orig = np.zeros(g_orig.shape)
        # Für die zusätzlichen Constraints:
        # (a) g_pos >= 0
        lbg_pos = np.zeros(g_pos.shape)
        ubg_pos = np.full(g_pos.shape, 1e10)  # sehr groß
        # (b) g_sep >= 0
        lbg_sep = np.zeros(g_sep.shape)
        ubg_sep = np.full(g_sep.shape, 1e10)
        
        #lbg_total = np.concatenate([lbg_orig, lbg_pos, lbg_sep])
        #ubg_total = np.concatenate([ubg_orig, ubg_pos, ubg_sep])

        if self.ObstacleSpawn:
            lbg_obs = np.zeros(g_obs.shape)
            ubg_obs = np.full(g_obs.shape, 1e10)
            lbg_total = np.concatenate([lbg_orig, lbg_pos, lbg_sep, lbg_obs])
            ubg_total = np.concatenate([ubg_orig, ubg_pos, ubg_sep, ubg_obs])
        else:
            lbg_total = np.concatenate([lbg_orig, lbg_pos, lbg_sep])
            ubg_total = np.concatenate([ubg_orig, ubg_pos, ubg_sep])
        
        sol = solver(x0=init_guess, p=p_val, lbg=lbg_total, ubg=ubg_total, lbx=lbx, ubx=ubx)
        opt_solution = sol['x'].full().flatten()
        
        # Extrahiere den ersten Steuerungsvektor (u0)
        u_opt = opt_solution[0:self.nu]

        # Extrahiere die prädizierte Zustandssequenz und forme sie in (N+1, nx)
        X_opt = opt_solution[self.nu * N:]
        X_opt = X_opt.reshape((N+1, self.nx))
        
        return np.array(u_opt), np.array(X_opt)
    
    
    def solve_mpc_slack(self, x0, target, p_other, N):
        """
        Soft‐constrained MPC mit Slack-Variablen für
        – Predator-Separation
        – optionale Hindernis-Abstände
        """

        # Gewichtung der Slack-Strafen
        W_sep = 1e3
        W_obs = 1e5

        # — Entscheidungsvariablen —
        U     = ca.SX.sym('U',      self.nu,    N)                      # Steuerungen
        X     = ca.SX.sym('X',      self.nx,    N+1)                    # Zustände
        S_sep = ca.SX.sym('S_sep',  N+1)                                # Slack für Separation
        if self.ObstacleSpawn:
            S_obs = ca.SX.sym('S_obs', self.num_Obstacles * (N+1))      # Slack für Hindernisse
        else:
            S_obs = ca.SX.sym('S_obs', 0)

        # — Parameter —
        x_init     = ca.SX.sym('x_init',      self.nx)
        target_sym = ca.SX.sym('target',      2)
        p_other_sym= ca.SX.sym('p_other',     2)

        # — Kosten & Gleichheits-Constraints —
        cost = 0
        g    = []
        # Anfangszustand
        g.append(X[:,0] - x_init)
        # Dynamik + laufende Kosten
        for k in range(N):
            x_next = ca.mtimes(self.A, X[:,k]) + ca.mtimes(self.B, U[:,k])
            g.append(X[:,k+1] - x_next)
            e = X[0:2,k] - target_sym
            cost += ca.mtimes([e.T, self.Q, e]) + ca.mtimes([U[:,k].T, self.R, U[:,k]])
        # Terminalkosten
        e = (X[0:2,N] - target_sym)*0
        cost += ca.mtimes([e.T, self.Q, e])
        g_orig = ca.vertcat(*g)

        # — Ungleichheits-Constraints —
        # (a) Positionskreis (hart)
        g_pos = [ self.world_radius**2 - (X[0,k]**2 + X[1,k]**2) for k in range(N+1) ]
        g_pos = ca.vertcat(*g_pos)

        # (b) Separation (soft)
        g_sep = []
        for k in range(N+1):
            expr = ((X[0,k]-p_other_sym[0])**2 + (X[1,k]-p_other_sym[1])**2
                    - (self.safe_distance+3.5)**2   #3.75
                    + S_sep[k])
            g_sep.append(expr)
        g_sep = ca.vertcat(*g_sep)

        # (c) Hindernisse (soft, falls aktiv)
        if self.ObstacleSpawn:
            g_obs = []
            idx = 0
            for m in range(self.num_Obstacles):
                for k in range(N+1):
                    expr = ((X[0,k]-self.Obstacle_positions[m,0])**2
                        + (X[1,k]-self.Obstacle_positions[m,1])**2
                        - (self.Obstacle_size+2.5)**2   #2.75
                        + S_obs[idx])
                    g_obs.append(expr)
                    idx += 1
            g_obs = ca.vertcat(*g_obs)
        else:
            g_obs = ca.SX([])

        # Gesamte Constraints
        g_total = ca.vertcat(g_orig, g_pos, g_sep, g_obs)

        # Slack‐Strafen in die Kosten
        # direkt nach W_sep/W_obs
        eps_sep = 0.05   # z.B. 5 cm Toleranz
        eps_obs = 0.10   # z.B. 10 cm Toleranz für Obstacles

        # … weiter unten in den Kosten statt S_sep**4:
        pen_sep = (S_sep / eps_sep)**4
        cost  += W_sep * ca.sum1(pen_sep)

        if self.ObstacleSpawn:
            pen_obs = (S_obs / eps_obs)**4
            cost   += W_obs * ca.sum1(pen_obs)

        # — NLP definieren —
        opt_vars = ca.vertcat(
            ca.reshape(U,     -1, 1),
            ca.reshape(X,     -1, 1),
            ca.reshape(S_sep, -1, 1),
            ca.reshape(S_obs, -1, 1),
        )
        nlp = {
            'x': opt_vars,
            'f': cost,
            'g': g_total,
            'p': ca.vertcat(x_init, target_sym, p_other_sym)
        }
        
        solver = ca.nlpsol('solver', 'ipopt', nlp,
                        {"ipopt.print_level": 0, "print_time": 0})

        # — Parameter‐Vektor & Initial Guess —
        p_val = np.concatenate((x0, target, p_other))
        U0     = np.zeros((self.nu, N))
        X0     = np.tile(x0.reshape(-1,1), (1, N+1))
        S0_sep = np.zeros((N+1,))
        S0_obs = np.zeros((self.num_Obstacles*(N+1),)) if self.ObstacleSpawn else np.zeros((0,))
        init_guess = np.concatenate([
            U0.reshape(-1,1),
            X0.reshape(-1,1),
            S0_sep.reshape(-1,1),
            S0_obs.reshape(-1,1),
        ], axis=0)

        # — Box‐Bounds für U und X —
        lbx_U = np.full((self.nu * N,), -self.max_acc)
        ubx_U = np.full((self.nu * N,),  self.max_acc)
        lbx_X, ubx_X = [], []
        for k in range(N+1):
            lbx_X += [-ca.inf, -ca.inf, -self.v_max, -self.v_max]
            ubx_X += [ ca.inf,  ca.inf,  self.v_max,  self.v_max]
        lbx_X = np.array(lbx_X)
        ubx_X = np.array(ubx_X)
        # Bounds für Slack-Variablen
        total_slack = (N+1) + (self.num_Obstacles*(N+1) if self.ObstacleSpawn else 0)
        lbx_slack = np.zeros((total_slack,))
        ubx_slack = np.full((total_slack,), 1e10)

        lbx = np.concatenate([lbx_U, lbx_X, lbx_slack])
        ubx = np.concatenate([ubx_U, ubx_X, ubx_slack])

        # — Bounds für Constraints (g) —
        lbg = np.concatenate([
            np.zeros(g_orig.shape),   # Gleichheits-Cs
            np.zeros(g_pos.shape),
            np.zeros(g_sep.shape),
            np.zeros(g_obs.shape),
        ])
        ubg = np.full(lbg.shape, 1e10)
        ubg[: g_orig.shape[0]] = 0     # Gleichheiten müssen exakt 0 sein

        # — Solver aufrufen (Dict‐Form) —
        sol = solver(x0=init_guess, p=p_val, lbg=lbg, ubg=ubg, lbx=lbx, ubx=ubx)

        stats = solver.stats()
        if stats.get('success',0)!=1 or stats.get('return_status')!='Solve_Succeeded':
            self.infeasible_count += 1
            #print("Infeasible count:", self.infeasible_count)
            #self.InfeasibleSolution = True

        # — Lösung extrahieren —
        w_opt = sol['x'].full().flatten()
        u_opt = w_opt[0 : self.nu]
        X_opt = w_opt[self.nu * N : self.nu * N + (N+1) * self.nx]
        X_opt = X_opt.reshape((N+1, self.nx))

        self.MPC_cost = cost

        return u_opt, X_opt
    

    def solve_mpc_testing(self, x0, target, p_other, N):
        '''
        # -----------------------------------
        # 1) Slack-Gewichte
        # -----------------------------------
        W_sep = 1e3
        W_obs = 1e3

        # -----------------------------------
        # 2) CasADi-Symbole definieren
        # -----------------------------------
        U     = ca.SX.sym('U',     self.nu, N)                   # Steuerungen
        X     = ca.SX.sym('X',     self.nx, N+1)                 # Zustände
        S_sep = ca.SX.sym('S_sep', N+1)                          # Slack für Separation
        if self.ObstacleSpawn:
            S_obs = ca.SX.sym('S_obs', self.num_Obstacles*(N+1))
        else:
            S_obs = ca.SX.sym('S_obs', 0)

        x_init      = ca.SX.sym('x_init',      self.nx)          # Startzustand
        target_s    = ca.SX.sym('target',      2)                # Zielpunkt
        p_other_s   = ca.SX.sym('p_other',     2)                # Position des anderen Predators

        # -----------------------------------
        # 3) Kostenfunktion & Gleichheits-Constraints
        # -----------------------------------
        cost = 0
        g    = []

        # 3.1) Initialzustand hart
        g.append(X[:,0] - x_init)

        # 3.2) Dynamik + laufende Kosten
        for k in range(N):
            x_next = ca.mtimes(self.A, X[:,k]) + ca.mtimes(self.B, U[:,k])
            g.append(X[:,k+1] - x_next)

            # Positionsfehler- und Steuerungskosten
            e = X[0:2,k] - target_s
            cost += ca.mtimes([e.T, self.Q, e]) \
                + ca.mtimes([U[:,k].T, self.R, U[:,k]])

        # 3.3) Terminalkosten
        eN = X[0:2,N] - target_s
        cost += ca.mtimes([eN.T, self.Q, eN])

        g_orig = ca.vertcat(*g)  # (nx*(N+1))×1

        # -----------------------------------
        # 4) Ungleichheits-Constraints (hart + soft)
        # -----------------------------------
        g_ineq = []

        # 4.1) Welt-Radius hart: ||pos||^2 <= world_radius^2  =>  world_radius^2 - (x^2 + y^2) >= 0
        for k in range(N+1):
            g_ineq.append(self.world_radius**2 - (X[0,k]**2 + X[1,k]**2))

        # 4.2) Separation hart: Abstand >= safe_distance
        for k in range(N+1):
            dx = X[0,k] - p_other_s[0]
            dy = X[1,k] - p_other_s[1]
            g_ineq.append(dx**2 + dy**2 - self.safe_distance**2)

        # 4.3) Separation weich im Puffer [d_min, d_min+1] via S_sep
        for k in range(N+1):
            dx = X[0,k] - p_other_s[0]
            dy = X[1,k] - p_other_s[1]
            expr = dx**2 + dy**2 - (self.safe_distance + 1.0)**2 + S_sep[k]
            g_ineq.append(expr)

        # 4.4) Hindernisse hart: Abstand >= Obstacle_size
        if self.ObstacleSpawn:
            for m in range(self.num_Obstacles):
                ox, oy = self.Obstacle_positions[m]
                for k in range(N+1):
                    dx = X[0,k] - ox
                    dy = X[1,k] - oy
                    g_ineq.append(dx**2 + dy**2 - self.Obstacle_size**2)

            # 4.5) Hindernis-Puffer weich im Bereich [r, r+1] via S_obs
            idx = 0
            for m in range(self.num_Obstacles):
                ox, oy = self.Obstacle_positions[m]
                for k in range(N+1):
                    dx = X[0,k] - ox
                    dy = X[1,k] - oy
                    expr = dx**2 + dy**2 - (self.Obstacle_size + 1.0)**2 + S_obs[idx]
                    g_ineq.append(expr)
                    idx += 1

        g_ineq = ca.vertcat(*g_ineq)  # Summe aller Ungleichungen

        # -----------------------------------
        # 5) Slack‐Kosten in die Kostenfunktion
        # -----------------------------------
        eps_sep = 0.05   # 5 cm erlaubte Soft-Abweichung
        eps_obs = 0.10   # 10 cm erlaubt für Hindernisse
        cost += W_sep * ca.sum1((S_sep/eps_sep)**4)
        if self.ObstacleSpawn:
            cost += W_obs * ca.sum1((S_obs/eps_obs)**4)

        # -----------------------------------
        # 6) NLP zusammenbauen
        # -----------------------------------
        opt_vars = ca.vertcat(
            ca.reshape(U,   -1, 1),
            ca.reshape(X,   -1, 1),
            ca.reshape(S_sep, -1, 1),
            ca.reshape(S_obs, -1, 1),
        )
        nlp = {
            'x': opt_vars,
            'f': cost,
            'g': ca.vertcat(g_orig, g_ineq),
            'p': ca.vertcat(x_init, target_s, p_other_s)
        }
        solver = ca.nlpsol('solver', 'ipopt', nlp, {
            "ipopt.print_level": 0,
            "print_time": 0,
            # explizite Warm-Start-Flags
            "ipopt.warm_start_init_point":      "yes",
            "ipopt.warm_start_mult_bound_push": 1e-6,
            "ipopt.warm_start_bound_push":      1e-6,
        })

        # -----------------------------------
        # 7) Warm-Start: Initial Guess erzeugen
        # -----------------------------------
        # Falls noch keine vorherige Lösung vorliegt: Null-Guess
        if self.prev_U_opt is None or self.prev_X_opt is None:
            U0 = np.zeros((self.nu, N))
            X0 = np.tile(x0.reshape(-1,1), (1, N+1))
        else:
            # Komplette U-Sequenz um einen Schritt “shift” aufbauen
            U0 = np.zeros((self.nu, N))
            #   Spalte 0..N-2 von prev_U_opt[ :, 1..N-1 ]
            U0[:, :-1] = self.prev_U_opt[:, 1:]
            #   Letztes Kommando des vorherigen Horizonts wiederholen
            U0[:,  -1] = self.prev_U_opt[:, -1]

            # Komplette X-Trajektorie um einen Schritt shift
            X0 = np.zeros((self.nx, N+1))
            X0[:, :-1] = self.prev_X_opt[:, 1:]  # States k=1..N
            X0[:,  -1] = X0[:, -2]               # Letzten Zustand duplizieren

        # Slack initial auf Null
        S0_sep = np.zeros((N+1,))
        if self.ObstacleSpawn:
            S0_obs = np.zeros((self.num_Obstacles*(N+1),))
        else:
            S0_obs = np.zeros((0,))

        # Letzter Schritt: Initial Guess-Kombination
        init_guess = np.concatenate([
            U0.reshape(-1,1),
            X0.reshape(-1,1),
            S0_sep.reshape(-1,1),
            S0_obs.reshape(-1,1),
        ], axis=0)

        # -----------------------------------
        # 8) Box-Bounds für U, X und Slack
        # -----------------------------------
        # 8.1) U-Bounds
        lbx_U = np.full((self.nu * N,), -self.max_acc)
        ubx_U = np.full((self.nu * N,),  self.max_acc)

        # 8.2) X-Bounds: Position unbeschränkt, Geschwindigkeit ±v_max
        lbx_X, ubx_X = [], []
        for _ in range(N+1):
            lbx_X += [-ca.inf, -ca.inf, -self.v_max, -self.v_max]
            ubx_X += [ ca.inf,  ca.inf,  self.v_max,  self.v_max]
        lbx_X = np.array(lbx_X)
        ubx_X = np.array(ubx_X)

        # 8.3) Slack-Bounds: S ≥ 0
        total_slack = (N+1) + (self.num_Obstacles*(N+1) if self.ObstacleSpawn else 0)
        lbx_s = np.zeros((total_slack,))
        ubx_s = np.full((total_slack,), 1e10)

        lbx = np.concatenate([lbx_U, lbx_X, lbx_s])
        ubx = np.concatenate([ubx_U, ubx_X, ubx_s])

        # -----------------------------------
        # 9) Bounds für Constraints (g)
        # -----------------------------------
        ng   = g_orig.size1() + g_ineq.size1()
        n_eq = g_orig.size1()

        lbg = np.zeros((ng,))
        ubg = np.full((ng,), 1e10)
        ubg[:n_eq] = 0   # erste n_eq = Gleichheits-Constraints => exakt 0

        # -----------------------------------
        # 10) Solve
        # -----------------------------------
        param_val = np.concatenate((x0, target, p_other))
        sol = solver(
            x0   = init_guess,
            p    = param_val,
            lbg  = lbg,
            ubg  = ubg,
            lbx  = lbx,
            ubx  = ubx
        )
        w_opt = sol['x'].full().flatten()

        # -----------------------------------
        # 11) Ergebnis extrahieren
        # -----------------------------------
        # 11.1) Komplette U-Sequenz (nu × N)
        U_seq = w_opt[0 : self.nu * N].reshape(self.nu, N)
        # 11.2) erstes Steuerungskommando u0 (dim = nu,)
        u0 = U_seq[:, 0].copy()

        # 11.3) X-Trajektorie (N+1, nx)
        idx_start = self.nu * N
        X_flat   = w_opt[idx_start : idx_start + (N+1)*self.nx]
        X_opt    = X_flat.reshape((N+1, self.nx))

        # -----------------------------------
        # 12) Warm-Start speichern
        # -----------------------------------
        self.prev_U_opt = U_seq.copy()         # Form (nu, N)
        self.prev_X_opt = X_opt.T.copy()       # Form (nx, N+1)

        return u0, X_opt
        '''
        """
        Soft‐constrained MPC mit Slack-Variablen für
        – Predator-Separation
        – optionale Hindernis-Abstände

        Warm‐Start: Falls self.prev_U_opt/self.prev_X_opt nicht None sind,
        verwende sie als Initial‐Guess (primal warm start).
        """

        # Gewichtung der Slack-Strafen
        W_sep = 1e3
        W_obs = 1e3

        # — Entscheidungsvariablen —
        U     = ca.SX.sym('U',      self.nu,    N)                      # Steuerungen
        X     = ca.SX.sym('X',      self.nx,    N+1)                    # Zustände
        S_sep = ca.SX.sym('S_sep',  N+1)                                # Slack für Separation
        if self.ObstacleSpawn:
            S_obs = ca.SX.sym('S_obs', self.num_Obstacles * (N+1))      # Slack für Hindernisse
        else:
            S_obs = ca.SX.sym('S_obs', 0)

        # — Parameter —
        x_init     = ca.SX.sym('x_init',      self.nx)
        target_sym = ca.SX.sym('target',      2)
        p_other_sym= ca.SX.sym('p_other',     2)

        # — Kosten & Gleichheits-Constraints —
        cost = 0
        g    = []
        # Anfangszustand
        g.append(X[:,0] - x_init)
        # Dynamik + laufende Kosten
        for k in range(N):
            x_next = ca.mtimes(self.A, X[:,k]) + ca.mtimes(self.B, U[:,k])
            g.append(X[:,k+1] - x_next)
            e = X[0:2,k] - target_sym
            cost += ca.mtimes([e.T, self.Q, e]) + ca.mtimes([U[:,k].T, self.R, U[:,k]])
        # Terminalkosten
        e = X[0:2,N] - target_sym
        cost += ca.mtimes([e.T, self.Q, e])
        g_orig = ca.vertcat(*g)

        # — Ungleichheits-Constraints —
        # (a) Positionskreis (hart)
        g_pos = [ self.world_radius**2 - (X[0,k]**2 + X[1,k]**2) for k in range(N+1) ]
        g_pos = ca.vertcat(*g_pos)

        # (b) Separation (soft)
        g_sep = []
        for k in range(N+1):
            expr = ((X[0,k]-p_other_sym[0])**2 + (X[1,k]-p_other_sym[1])**2
                    - (self.safe_distance+4)**2
                    + S_sep[k])
            g_sep.append(expr)
        g_sep = ca.vertcat(*g_sep)

        # (c) Hindernisse (soft, falls aktiv)
        if self.ObstacleSpawn:
            g_obs = []
            idx = 0
            for m in range(self.num_Obstacles):
                for k in range(N+1):
                    expr = ((X[0,k]-self.Obstacle_positions[m,0])**2
                        + (X[1,k]-self.Obstacle_positions[m,1])**2
                        - (self.Obstacle_size+2)**2
                        + S_obs[idx])
                    g_obs.append(expr)
                    idx += 1
            g_obs = ca.vertcat(*g_obs)
        else:
            g_obs = ca.SX([])

        # Gesamte Constraints
        g_total = ca.vertcat(g_orig, g_pos, g_sep, g_obs)

        # Slack‐Strafen in die Kosten
        eps_sep = 0.05   # z.B. 5 cm Toleranz
        eps_obs = 0.10   # z.B. 10 cm Toleranz für Obstacles

        pen_sep = (S_sep / eps_sep)**4
        cost  += W_sep * ca.sum1(pen_sep)

        if self.ObstacleSpawn:
            pen_obs = (S_obs / eps_obs)**4
            cost   += W_obs * ca.sum1(pen_obs)

        # — NLP definieren —
        opt_vars = ca.vertcat(
            ca.reshape(U,     -1, 1),
            ca.reshape(X,     -1, 1),
            ca.reshape(S_sep, -1, 1),
            ca.reshape(S_obs, -1, 1),
        )
        nlp = {
            'x': opt_vars,
            'f': cost,
            'g': g_total,
            'p': ca.vertcat(x_init, target_sym, p_other_sym)
        }
        opts = {
        "ipopt.print_level": 0,
        "print_time": 0,
        }
        solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

        # — Parameter‐Vektor —
        p_val = np.concatenate((x0, target, p_other))

        # — Initial Guess vorbereiten (Warm‐Start) —
        # Anzahl Elemente:
        nU    = self.nu * N
        nX    = self.nx * (N+1)
        nSep  = (N+1)
        nObs  = (self.num_Obstacles * (N+1)) if self.ObstacleSpawn else 0
        total_vars = nU + nX + nSep + nObs

        if (self.prev_U_opt is not None) and (self.prev_X_opt is not None):
            # 1. Hardware‐Update: Die simulierten Zustände sind einen Schritt weiter
            #    simuliert. Der „neue“ Startzustand x0 ≈ prev_X_opt[1]
            #    => Darum schieben wir die Trajektorie um eine Position nach vorn.

            # 2. U-Verschiebung: 
            U_prev = self.prev_U_opt       # (nu, N)
            U0 = np.zeros_like(U_prev)     # gleicher Shape
            # für k = 0 .. N-2: U0[k] = U_prev[k+1]
            U0[:, :-1] = U_prev[:, 1:]
            # letzte Steuerung am Ende Horizon auf Null (oder bleibende Kontrolle):
            U0[:, -1] = 0.0

            # 3. X-Verschiebung:
            X_prev = self.prev_X_opt       # (N+1, nx)
            # Achtung: X_prev definiert X[0]..X[N] in „t“
            # neuer Guess X0[k] = X_prev[k+1] für k=0..N-1
            # Am Ende Horizon kannst du X_prev[N] kopieren oder eine Ein‐Schritt‐Dynamik-Approx prüfen.
            X_shifted = np.zeros_like(X_prev)  # (N+1, nx)
            X_shifted[:-1, :] = X_prev[1:, :]  # k=0..N-1 ← X_prev[1..N]
            X_shifted[-1, :] = X_prev[-1, :]   # Einfach den letzten alten Zustand nochmal

            # Jetzt reshape in das Format (nx, N+1)^T zum Flatten:
            X0 = X_shifted.T  # shape: (nx, N+1)

            # 4. Slacks auf Null
            S0_sep = np.zeros((N+1,))
            S0_obs = np.zeros((self.num_Obstacles*(N+1),)) if self.ObstacleSpawn else np.zeros((0,))

            # 5. concat & flatten:
            init_guess = np.concatenate([
                U0.reshape(-1,1),
                X0.reshape(-1,1),
                S0_sep.reshape(-1,1),
                S0_obs.reshape(-1,1),
            ], axis=0)
        else:
            # Erster Solve wie gehabt:
            init_guess = np.zeros((total_vars,1))
        lbx_U = np.full((nU,), -self.max_acc)
        ubx_U = np.full((nU,),  self.max_acc)

        lbx_X, ubx_X = [], []
        for k in range(N+1):
            lbx_X += [-ca.inf, -ca.inf, -self.v_max, -self.v_max]
            ubx_X += [ ca.inf,  ca.inf,  self.v_max,  self.v_max]
        lbx_X = np.array(lbx_X)
        ubx_X = np.array(ubx_X)

        # Bounds für Slack-Variablen
        lbx_slack = np.zeros((nSep + nObs,))
        ubx_slack = np.full((nSep + nObs,), 1e10)

        lbx = np.concatenate([lbx_U, lbx_X, lbx_slack])
        ubx = np.concatenate([ubx_U, ubx_X, ubx_slack])

        # — Bounds für Constraints (g) —
        lbg = np.concatenate([
            np.zeros(g_orig.shape),   # Gleichheits-Cs (== 0)
            np.zeros(g_pos.shape),    # harten Pos-Constraints (≥ 0, implementiert als g_pos ≥ 0)
            np.zeros(g_sep.shape),    # Separation (slack)
            np.zeros(g_obs.shape),    # Obstacles (slack)
        ])
        ubg = np.full(lbg.shape, 1e10)
        ubg[: g_orig.shape[0]] = 0     # Gleichheits‐Constraints müssen exakt 0 sein

        # — Solver aufrufen (mit Warm‐Start‐Init) —
        sol = solver(x0=init_guess, p=p_val, lbg=lbg, ubg=ubg, lbx=lbx, ubx=ubx)

        stats = solver.stats()
        if stats.get('success',0)!=1 or stats.get('return_status')!='Solve_Succeeded':
            self.infeasible_count += 1
            self.InfeasibleSolution = True

        # — Lösung extrahieren —
        w_opt = sol['x'].full().flatten()
        #  Aus w_opt die Steuerung u_opt (nur die ersten nu Elemente)
        u_opt = w_opt[0 : self.nu * N].reshape(self.nu, N)
        #  Aus w_opt die Trajektorie X_opt (irgendwo danach)
        start_X = self.nu * N
        end_X   = start_X + self.nx * (N+1)
        X_opt_flat = w_opt[start_X : end_X]
        X_opt = X_opt_flat.reshape((N+1, self.nx))

        # — Warm-Start‐Daten speichern —
        self.prev_U_opt = u_opt.copy()
        self.prev_X_opt = X_opt.copy()

        
        u_opt_RH = w_opt[0 : self.nu]
        X_opt_RH = w_opt[self.nu * N : self.nu * N + (N+1) * self.nx]
        X_opt_RH = X_opt.reshape((N+1, self.nx))

        return u_opt_RH, X_opt_RH


    def solve_mpc_shielding_accel(self, x0, a_desired, p_other, N):
        """
        MPC-Variante, die einen gewünschten Beschleunigungsvektor a_desired ∈ ℝ² trackt,
        unter Einhaltung von Soft-Constraints (Separation, Hindernisse etc.)
        """

        W_sep = 1e3
        W_obs = 1e5

        # Entscheidungsvariablen
        U = ca.SX.sym('U', self.nu, N)
        X = ca.SX.sym('X', self.nx, N+1)
        S_sep = ca.SX.sym('S_sep', N+1)
        if self.ObstacleSpawn:
            S_obs = ca.SX.sym('S_obs', self.num_Obstacles * (N+1))
        else:
            S_obs = ca.SX.sym('S_obs', 0)

        # Parameter
        x_init = ca.SX.sym('x_init', self.nx)
        a_desired_sym = ca.SX.sym('a_desired', 2)
        p_other_sym = ca.SX.sym('p_other', 2)

        # Kosten und Constraints
        cost = 0
        g = [X[:, 0] - x_init]

        for k in range(N):
            x_next = ca.mtimes(self.A, X[:, k]) + ca.mtimes(self.B, U[:, k])
            g.append(X[:, k+1] - x_next)

            # Ziel: gewünschte Beschleunigung folgen
            delta_a = U[:, k] - a_desired_sym
            cost += ca.mtimes([delta_a.T, self.R, delta_a])

        g_orig = ca.vertcat(*g)

        # Positionskreis
        g_pos = [self.world_radius**2 - (X[0, k]**2 + X[1, k]**2) for k in range(N+1)]
        g_pos = ca.vertcat(*g_pos)

        # Separation
        g_sep = []
        for k in range(N+1):
            expr = ((X[0,k]-p_other_sym[0])**2 + (X[1,k]-p_other_sym[1])**2
                    - (self.safe_distance + 2)**2 + S_sep[k])
            g_sep.append(expr)
        g_sep = ca.vertcat(*g_sep)

        # Hindernisse
        if self.ObstacleSpawn:
            g_obs = []
            idx = 0
            for m in range(self.num_Obstacles):
                for k in range(N+1):
                    expr = ((X[0,k]-self.Obstacle_positions[m,0])**2
                            + (X[1,k]-self.Obstacle_positions[m,1])**2
                            - (self.Obstacle_size + 1.5)**2 + S_obs[idx])
                    g_obs.append(expr)
                    idx += 1
            g_obs = ca.vertcat(*g_obs)
        else:
            g_obs = ca.SX([])

        g_total = ca.vertcat(g_orig, g_pos, g_sep, g_obs)

        # Slack-Strafen
        eps_sep = 0.05
        eps_obs = 0.10
        cost += W_sep * ca.sum1((S_sep / eps_sep)**4)
        if self.ObstacleSpawn:
            cost += W_obs * ca.sum1((S_obs / eps_obs)**4)

        # NLP definieren
        opt_vars = ca.vertcat(
            ca.reshape(U, -1, 1),
            ca.reshape(X, -1, 1),
            ca.reshape(S_sep, -1, 1),
            ca.reshape(S_obs, -1, 1),
        )
        nlp = {
            'x': opt_vars,
            'f': cost,
            'g': g_total,
            'p': ca.vertcat(x_init, a_desired_sym, p_other_sym)
        }

        solver = ca.nlpsol('solver', 'ipopt', nlp, {
            "ipopt.print_level": 0,
            "print_time": 0
        })

        # Initialisierung
        p_val = np.concatenate((x0, a_desired, p_other))
        U0 = np.zeros((self.nu, N))
        X0 = np.tile(x0.reshape(-1,1), (1, N+1))
        S0_sep = np.zeros((N+1,))
        S0_obs = np.zeros((self.num_Obstacles*(N+1),)) if self.ObstacleSpawn else np.zeros((0,))
        init_guess = np.concatenate([
            U0.reshape(-1,1),
            X0.reshape(-1,1),
            S0_sep.reshape(-1,1),
            S0_obs.reshape(-1,1),
        ], axis=0)

        # Box-Bounds
        lbx_U = np.full((self.nu * N,), -self.max_acc)
        ubx_U = np.full((self.nu * N,),  self.max_acc)
        lbx_X, ubx_X = [], []
        for k in range(N+1):
            lbx_X += [-ca.inf, -ca.inf, -self.v_max, -self.v_max]
            ubx_X += [ ca.inf,  ca.inf,  self.v_max,  self.v_max]
        lbx_X = np.array(lbx_X)
        ubx_X = np.array(ubx_X)
        total_slack = (N+1) + (self.num_Obstacles*(N+1) if self.ObstacleSpawn else 0)
        lbx_slack = np.zeros((total_slack,))
        ubx_slack = np.full((total_slack,), 1e10)
        lbx = np.concatenate([lbx_U, lbx_X, lbx_slack])
        ubx = np.concatenate([ubx_U, ubx_X, ubx_slack])

        lbg = np.concatenate([
            np.zeros(g_orig.shape),
            np.zeros(g_pos.shape),
            np.zeros(g_sep.shape),
            np.zeros(g_obs.shape),
        ])
        ubg = np.full(lbg.shape, 1e10)
        ubg[: g_orig.shape[0]] = 0

        sol = solver(x0=init_guess, p=p_val, lbg=lbg, ubg=ubg, lbx=lbx, ubx=ubx)

        stats = solver.stats()
        if stats.get('success', 0) != 1 or stats.get('return_status') != 'Solve_Succeeded':
            self.infeasible_count += 1

        w_opt = sol['x'].full().flatten()
        u_opt = w_opt[0 : self.nu]
        X_opt = w_opt[self.nu * N : self.nu * N + (N+1) * self.nx]
        X_opt = X_opt.reshape((N+1, self.nx))

        self.MPC_cost = cost

        U_opt_flat_complete = w_opt[0 : self.nu * N]
        U_opt_complete = U_opt_flat_complete.reshape(self.nu, N)   # Shape: (2, N)

        #print("Desired Acceleration:", a_desired)
        #print("Acceleration from Shielding MPC:", U_opt_complete)
        #time.sleep(20)

        return u_opt, X_opt
    
    def solve_mpc_shielding_accel2(self, x0, a_desired, p_other, N):
        """
        Shielding-MPC mit:
        - Tracking-Kosten für u₀ ≈ a_desired
        - ab k=1 nur noch Steuerungsaufwand ||u_k||_R^2
        - alle Soft-Constraints (Separation, Obstacles) wie gehabt
        """

        W_sep = 1e3
        W_obs = 1e5
        w0 = 1.0  # Gewicht für Tracking im ersten Schritt

        self.R_0 = self.R*1000

        # Entscheidungsvariablen
        U     = ca.SX.sym('U', self.nu,    N)
        X     = ca.SX.sym('X', self.nx,    N+1)
        S_sep = ca.SX.sym('S_sep', N+1)
        if self.ObstacleSpawn:
            S_obs = ca.SX.sym('S_obs', self.num_Obstacles*(N+1))
        else:
            S_obs = ca.SX.sym('S_obs', 0)

        # Parameter
        x_init        = ca.SX.sym('x_init',      self.nx)
        a_desired_sym = ca.SX.sym('a_desired',   2)
        p_other_sym   = ca.SX.sym('p_other',     2)

        # Kosten und Constraints
        cost = 0
        g    = [X[:,0] - x_init]

        # Dynamik + Tracking-Kosten
        for k in range(N):
            # Dynamik-Constraint
            x_next = ca.mtimes(self.A, X[:,k]) + ca.mtimes(self.B, U[:,k])
            g.append(X[:,k+1] - x_next)

            if k == 0:
                # erstes Tracking
                delta = U[:,k] - a_desired_sym
                cost += w0 * ca.mtimes([delta.T, self.R*1000, delta])
            else:
                # ab k=1 nur Steuerungsaufwand
                cost += ca.mtimes([U[:,k].T, self.R*1000, U[:,k]])

        g_orig = ca.vertcat(*g)

        # Positionskreis (hart)
        g_pos = [self.world_radius**2 - (X[0,k]**2 + X[1,k]**2)
                for k in range(N+1)]
        g_pos = ca.vertcat(*g_pos)

        # Separation (soft)
        g_sep = []
        for k in range(N+1):
            expr = ((X[0,k]-p_other_sym[0])**2 + (X[1,k]-p_other_sym[1])**2
                    - (self.safe_distance+3.5)**2 + S_sep[k])
            g_sep.append(expr)
        g_sep = ca.vertcat(*g_sep)

        # Obstacles (soft)
        if self.ObstacleSpawn:
            g_obs = []
            idx = 0
            for m in range(self.num_Obstacles):
                for k in range(N+1):
                    expr = ((X[0,k]-self.Obstacle_positions[m,0])**2
                            + (X[1,k]-self.Obstacle_positions[m,1])**2
                            - (self.Obstacle_size+2.5)**2 + S_obs[idx])
                    g_obs.append(expr)
                    idx += 1
            g_obs = ca.vertcat(*g_obs)
        else:
            g_obs = ca.SX([])

        # alle Constraints zusammen
        g_total = ca.vertcat(g_orig, g_pos, g_sep, g_obs)

        # Slack-Strafen
        eps_sep = 0.05
        eps_obs = 0.10
        cost += W_sep * ca.sum1((S_sep/eps_sep)**4)
        if self.ObstacleSpawn:
            cost += W_obs * ca.sum1((S_obs/eps_obs)**4)

        # NLP definieren
        opt_vars = ca.vertcat(
            ca.reshape(U,     -1, 1),
            ca.reshape(X,     -1, 1),
            ca.reshape(S_sep, -1, 1),
            ca.reshape(S_obs, -1, 1),
        )
        nlp = {
            'x': opt_vars,
            'f': cost,
            'g': g_total,
            'p': ca.vertcat(x_init, a_desired_sym, p_other_sym)
        }
        solver = ca.nlpsol('solver', 'ipopt', nlp, {"ipopt.print_level":0,"print_time":0})

        # Initialisierung
        p_val = np.concatenate((x0, a_desired, p_other))
        U0     = np.zeros((self.nu, N))
        X0     = np.tile(x0.reshape(-1,1),(1,N+1))
        S0_sep = np.zeros((N+1,))
        S0_obs = np.zeros((self.num_Obstacles*(N+1),)) if self.ObstacleSpawn else np.zeros((0,))
        init_guess = np.concatenate([
            U0.reshape(-1,1),
            X0.reshape(-1,1),
            S0_sep.reshape(-1,1),
            S0_obs.reshape(-1,1),
        ], axis=0)

        # Box-Bounds
        lbx_U = np.full((self.nu*N,), -self.max_acc)
        ubx_U = np.full((self.nu*N,),  self.max_acc)
        lbx_X, ubx_X = [], []
        for k in range(N+1):
            lbx_X += [-ca.inf,-ca.inf, -self.v_max, -self.v_max]
            ubx_X += [ ca.inf, ca.inf,  self.v_max,  self.v_max]
        lbx_X = np.array(lbx_X); ubx_X = np.array(ubx_X)
        total_slack = (N+1) + (self.num_Obstacles*(N+1) if self.ObstacleSpawn else 0)
        lbx_slack = np.zeros((total_slack,)); ubx_slack = np.full((total_slack,),1e10)
        lbx = np.concatenate([lbx_U, lbx_X, lbx_slack])
        ubx = np.concatenate([ubx_U, ubx_X, ubx_slack])

        # Bounds für Constraints
        lbg = np.concatenate([
            np.zeros(g_orig.shape),
            np.zeros(g_pos.shape),
            np.zeros(g_sep.shape),
            np.zeros(g_obs.shape),
        ])
        ubg = np.full(lbg.shape, 1e10)
        ubg[:g_orig.shape[0]] = 0

        # Solve
        sol = solver(x0=init_guess, p=p_val, lbg=lbg, ubg=ubg, lbx=lbx, ubx=ubx)
        stats = solver.stats()
        if stats.get('success',0)!=1 or stats.get('return_status')!='Solve_Succeeded':
            self.infeasible_count += 1

        w_opt = sol['x'].full().flatten()
        u_opt = w_opt[0:self.nu]  # nur u₀ wird ausgegeben
        X_opt = w_opt[self.nu*N : self.nu*N + (N+1)*self.nx]
        X_opt = X_opt.reshape((N+1,self.nx))

        self.MPC_cost = cost

        U_opt_flat_complete = w_opt[0 : self.nu * N]
        U_opt_complete = U_opt_flat_complete.reshape(self.nu, N)   # Shape: (2, N)

        #print("Desired Acceleration:", a_desired)
        #print("Acceleration from Shielding MPC:", U_opt_complete)
        #time.sleep(20)

        return u_opt, X_opt


    
    def get_nearest_prey(self, predator_index):
        # Aktuelle Position des Predators
        predator_pos = self.predator_positions[predator_index]
        min_distance = float('inf')
        nearest_prey_index = None

        # Iteriere über alle Preys
        for j in range(self.num_preys):
            if self.prey_alive[j]:
                # Berechne den euklidischen Abstand zwischen Predator und Prey
                prey_pos = self.prey_positions[j]
                distance = np.linalg.norm(predator_pos - prey_pos)
                # Aktualisiere, falls dieser Prey näher ist
                if distance < min_distance:
                    min_distance = distance
                    nearest_prey_index = j

        return nearest_prey_index, min_distance
    


    def get_observations(self):
        """
        Baut für jeden Agenten den vollständigen Beobachtungsvektor auf.
        enthält:
          - eigene pos/vel
          - eigene letzte Action (Offset) + Partner-Offset
          - den anderen Predator (relativ)
          - alle Preys: alive, dx, dy, speed
          - Hindernisse: dx, dy (falls aktiv)
        """
        '''
        obs_dict = {}
        for i, agent_id in enumerate(self.agents):
            # Eigener Zustand
            px, py = self.predator_positions[i]
            vx, vy = self.predator_velocities[i]

            obs = [
                # 1) Eigene Position & Geschwindigkeit
                px / self.world_radius,
                py / self.world_radius,
                vx / self.v_max,
                vy / self.v_max,
            ]

            # 2) Eigene letzte Aktion oder Beschleunigung
            if self.Agent_Configuration == 1 or self.Agent_Configuration == 3:
                # MPC-Mode
                obs += list(self.prev_target_point[agent_id])

            elif self.Agent_Configuration == 2:
                # Direkter Accel-Mode
                obs += list(self.prev_acceleration[agent_id])

            # 3) Partner-Agenten-Action (Δx, Δy)
            other_id = self.agents[1 - i]
            if self.Agent_Configuration == 1 or self.Agent_Configuration == 3:
                # End2End
                obs += list(self.prev_target_point[other_id])

            elif self.Agent_Configuration == 2:
                # End2End
                obs += list(self.prev_acceleration[other_id])

            # 4) Anderer Predator: pos/vel relativ
            j = 1 - i
            ox, oy = self.predator_positions[j]
            ovx, ovy = self.predator_velocities[j]
            obs += [
                (ox - px) / self.world_radius,
                (oy - py) / self.world_radius,
                ovx / self.v_max,
                ovy / self.v_max,
            ]

            # 5) Preys: alive, dx, dy, speed_norm
            for k in range(self.num_preys):
                alive = 1.0 if self.prey_alive[k] else 0.0
                dx = self.prey_positions[k, 0] - px
                dy = self.prey_positions[k, 1] - py
                speed_norm = np.linalg.norm(self.prey_velocities[k]) / self.prey_v_max
                obs += [
                    alive,
                    dx / self.world_radius,
                    dy / self.world_radius,
                    speed_norm,
                ]

            # 6) Hindernisse (falls aktiviert)
            if self.ObstacleSpawn:
                for ox, oy in self.Obstacle_positions:
                    obs += [
                        (ox - px) / self.world_radius,
                        (oy - py) / self.world_radius,
                    ]

            # fertig für diesen Agenten
            obs_dict[agent_id] = np.array(obs, dtype=np.float32)

        return obs_dict'''
        obs_dict = {}
        for i, agent_id in enumerate(self.agents):
            # Eigener Zustand
            px, py = self.predator_positions[i]
            vx, vy = self.predator_velocities[i]

            # 1) Globale Position in Polarkoordinaten
            r_global = np.sqrt(px**2 + py**2) / self.world_radius
            theta_global = (np.arctan2(py, px) + np.pi) / (2 * np.pi)  # normiert auf [0,1]

            obs = [r_global, theta_global,
                   vx / self.v_max, vy / self.v_max]

            # Hilfsfunktion: Cartesian zu Polar normiert
            def cart2polar_norm(dx, dy, norm_radius):
                r = np.sqrt(dx**2 + dy**2) / norm_radius
                theta = (np.arctan2(dy, dx) + np.pi) / (2 * np.pi)
                return r, theta

            # 2) Eigene letzte Aktion oder Beschleunigung
            if self.Agent_Configuration in (1, 3):  # MPC-Mode: prev_target_point als Cartesian
                dx_a, dy_a = self.prev_target_point[agent_id]
                r_a, theta_a = cart2polar_norm(dx_a, dy_a, self.world_radius)
                obs += [r_a, theta_a]
            elif self.Agent_Configuration == 2:       # Direkter Accel-Mode: prev_acceleration als Cartesian
                dx_a, dy_a = self.prev_acceleration[agent_id]
                r_a, theta_a = cart2polar_norm(dx_a, dy_a, self.v_max)
                obs += [r_a, theta_a]
            elif self.Agent_Configuration == 4:       # Direkter Accel-Mode: prev_acceleration als Cartesian (MPC Shielding Configuration)
                dx_a, dy_a = self.prev_acceleration[agent_id]
                r_a, theta_a = cart2polar_norm(dx_a, dy_a, self.v_max)
                obs += [r_a, theta_a]

            # 3) Partner-Agenten-Action
            other_id = self.agents[1 - i]
            if self.Agent_Configuration in (1, 3):
                dx_o, dy_o = self.prev_target_point[other_id]
                r_o, theta_o = cart2polar_norm(dx_o, dy_o, self.world_radius)
                obs += [r_o, theta_o]
            elif self.Agent_Configuration == 2:
                dx_o, dy_o = self.prev_acceleration[other_id]
                r_o, theta_o = cart2polar_norm(dx_o, dy_o, self.v_max)
                obs += [r_o, theta_o]
            elif self.Agent_Configuration == 4:  # Shielding MPC
                dx_o, dy_o = self.prev_acceleration[other_id]
                r_o, theta_o = cart2polar_norm(dx_o, dy_o, self.v_max)
                obs += [r_o, theta_o]

            # 4) Anderer Predator: relative Position in Polarkoordinaten
            j = 1 - i
            ox, oy = self.predator_positions[j]
            ovx, ovy = self.predator_velocities[j]
            dx_p = ox - px
            dy_p = oy - py
            r_rel_pred, theta_rel_pred = cart2polar_norm(dx_p, dy_p, self.world_radius)
            obs += [r_rel_pred, theta_rel_pred,
                    ovx / self.v_max, ovy / self.v_max]

            # 5) Preys: alive, relative Position in Polarkoordinaten, normiertes Tempo
            for k in range(self.num_preys):
                alive = 1.0 if self.prey_alive[k] else 0.0
                dx_prey = self.prey_positions[k, 0] - px
                dy_prey = self.prey_positions[k, 1] - py
                r_rel, theta_rel = cart2polar_norm(dx_prey, dy_prey, self.world_radius)
                speed_norm = np.linalg.norm(self.prey_velocities[k]) / self.prey_v_max
                obs += [alive, r_rel, theta_rel, speed_norm]

            # 6) Hindernisse (falls aktiviert): relative Position in Polarkoordinaten
            if self.ObstacleSpawn:
                for ox_i, oy_i in self.Obstacle_positions:
                    dx_o_i = ox_i - px
                    dy_o_i = oy_i - py
                    r_rel_o, theta_rel_o = cart2polar_norm(dx_o_i, dy_o_i, self.world_radius)
                    obs += [r_rel_o, theta_rel_o]

            obs_dict[agent_id] = np.array(obs, dtype=np.float32)

        return obs_dict

    def reset(self, *, seed=None, options=None):
        # Entferne den alten Kreis, falls vorhanden
        

        #np.random.seed(0)  #-> immer wieder neu randomized   seeds[0,42,123,2024,9999]


        if hasattr(self, 'circle'):
            self.circle.remove()

        #self.world_size = np.random.randint(15, 40)
        self.world_radius = 40
        self.world_radius = self.world_size / 2

        self.ax.set_xlim(-self.world_radius, self.world_radius)
        self.ax.set_ylim(-self.world_radius, self.world_radius)

        # Zeichne einen Kreis zur Darstellung der Weltbegrenzung
        self.circle = plt.Circle((0, 0), self.world_radius, color='black', fill=False, linestyle='--', linewidth=1)
        self.ax.add_artist(self.circle)

        self.episode_target_points = {agent: [] for agent in self.agents}
        self.episode_predictions = {agent: [] for agent in self.agents}

        self.PredPred_Collision = False
        self.PredObs_Collision = False
        self.InfeasibleSolution = False

        self.prev_U_opt = None
        self.prev_X_opt = None

        self.MPC_cost = 0

        '''
        # Initialisiere Predator-Positionen (polare Koordinaten)
        self.predator_positions = np.zeros((self.num_predators, 2))
        for i in range(self.num_predators):
            angle = np.random.uniform(0, 2 * np.pi)
            radius = np.random.uniform(0, self.world_radius)
            self.predator_positions[i, 0] = radius * np.cos(angle)
            self.predator_positions[i, 1] = radius * np.sin(angle)

        # Setze Geschwindigkeiten der Predator auf 0
        self.predator_velocities = np.zeros((self.num_predators, 2))

        # Initialisiere Prey-Positionen und Geschwindigkeiten
        self.prey_positions = np.zeros((self.num_preys, 2))
        self.prey_velocities = np.zeros((self.num_preys, 2))
        for i in range(self.num_preys):
            angle = np.random.uniform(0, 2 * np.pi)
            radius = np.random.uniform(0, self.world_radius)
            self.prey_positions[i, 0] = radius * np.cos(angle)
            self.prey_positions[i, 1] = radius * np.sin(angle)
        self.prey_alive = np.ones(self.num_preys, dtype=bool)
        '''

        self.predator_positions = np.zeros((self.num_predators, 2), dtype=np.float32)
        self.predator_velocities = np.zeros((self.num_predators, 2), dtype=np.float32)
        
        angle_pred1 = 0
        angle_pred2 = 150

        radius_pred1 = 14
        radius_pred2 = 1

        self.predator_positions[0] = np.array([radius_pred1 * np.cos(angle_pred1), radius_pred1 * np.sin(angle_pred1)], dtype=np.float32)
        self.predator_positions[1] = np.array([radius_pred2 * np.cos(angle_pred2), radius_pred2 * np.sin(angle_pred2)], dtype=np.float32)

        self.prey_positions   = np.zeros((self.num_preys,   2), dtype=np.float32)
        self.prey_velocities  = np.zeros((self.num_preys,   2), dtype=np.float32)
        self.prey_alive       = np.ones (self.num_preys,   dtype=bool)

        angle_prey1 = 115
        angle_prey2 = 150
        angle_prey3 = 200

        radius_prey1 = 3
        radius_prey2 = 10
        radius_prey3 = 14

        self.prey_positions[0] = np.array([radius_prey1 * np.cos(angle_prey1), radius_prey1 * np.sin(angle_prey1)], dtype=np.float32)
        self.prey_positions[1] = np.array([radius_prey2 * np.cos(angle_prey2), radius_prey2 * np.sin(angle_prey2)], dtype=np.float32)
        self.prey_positions[2] = np.array([radius_prey3 * np.cos(angle_prey3), radius_prey3 * np.sin(angle_prey3)], dtype=np.float32)


        '''
        for i in range(self.num_predators):
            while True:
                angle  = np.random.uniform(0, 2 * np.pi)
                radius = np.random.uniform(0, self.world_radius)
                pos    = np.array([radius * np.cos(angle), radius * np.sin(angle)], dtype=np.float32)

                # für den ersten Agenten immer okay
                if i == 0:
                    self.predator_positions[i] = pos
                    break

                # prüfe Abstand zu allen schon platzierten Predators
                dists = np.linalg.norm(self.predator_positions[:i] - pos, axis=1)
                if np.all(dists >= 4):
                    self.predator_positions[i] = pos
                    break

        # --- Prey-Spawn mit Mindestabstand untereinander UND zu Predators ---
        self.prey_positions   = np.zeros((self.num_preys,   2), dtype=np.float32)
        self.prey_velocities  = np.zeros((self.num_preys,   2), dtype=np.float32)
        self.prey_alive       = np.ones (self.num_preys,   dtype=bool)
        for i in range(self.num_preys):
            while True:
                angle  = np.random.uniform(0, 2 * np.pi)
                radius = np.random.uniform(0, self.world_radius)
                pos    = np.array([radius * np.cos(angle), radius * np.sin(angle)], dtype=np.float32)

                ok = True
                # 1) Abstand zu allen anderen Preys prüfen
                if i > 0:
                    dists_prey = np.linalg.norm(self.prey_positions[:i] - pos, axis=1)
                    if np.any(dists_prey < 4):
                        ok = False

                # 2) Abstand zu allen Predators prüfen
                if ok:
                    dists_pred = np.linalg.norm(self.predator_positions - pos, axis=1)
                    if np.any(dists_pred < 4):
                        ok = False

                if ok:
                    self.prey_positions[i]  = pos
                    break
        '''

        # Für Beobachtungen: speichere Vorher-Zustände
        self.predator_pos_previous = np.copy(self.predator_positions)
        self.prey_pos_previous = np.copy(self.prey_positions)

        if self.Agent_Configuration == 1 or self.Agent_Configuration == 3:   # Agents that uses MPC
            self.prev_target_point = {
                agent_id: np.zeros(2, dtype=np.float32)
                for agent_id in self.agents
            }

        elif self.Agent_Configuration == 2:
            self.prev_acceleration =  {              
                agent_id: np.zeros(2, dtype=np.float32)
                for agent_id in self.agents
            }
        
        elif self.Agent_Configuration == 4:         # Shielding MPC that takes acceleration values
            self.prev_acceleration =  {              
                agent_id: np.zeros(2, dtype=np.float32)
                for agent_id in self.agents
            }

        if self.ObstacleSpawn:
            self.Obstacle_positions = np.zeros((self.num_Obstacles,   2), dtype=np.float32)

            obstacle_angle1 = 133
            obstacle_angle2 = 270
            obstacle_angle3 = 110

            obstacle_radius1 = 10
            obstacle_radius2 = -9
            obstacle_radius3 = 15

            self.Obstacle_positions[0] = np.array([obstacle_radius1 * np.cos(obstacle_angle1), obstacle_radius1 * np.sin(obstacle_angle1)], dtype=np.float32)
            self.Obstacle_positions[1] = np.array([obstacle_radius2 * np.cos(obstacle_angle2), obstacle_radius2 * np.sin(obstacle_angle2)], dtype=np.float32)
            self.Obstacle_positions[2] = np.array([obstacle_radius3 * np.cos(obstacle_angle3), obstacle_radius3 * np.sin(obstacle_angle3)], dtype=np.float32)
        '''
        ### Obstacles Spawn ######################################################################################
        if self.ObstacleSpawn:
            obstacles = []  # Liste der bereits validierten Hindernispositionen
            while len(obstacles) < self.num_Obstacles:
                obstacle_angle = np.random.uniform(0, 2 * np.pi)
                obstacle_radius = np.random.uniform(0, self.world_radius - 2 * self.Obstacle_size)
                candidate = np.array([obstacle_radius * np.cos(obstacle_angle),
                                    obstacle_radius * np.sin(obstacle_angle)])
                valid = True
                # Prüfe Abstand zu Predators und Preys
                for pos in np.vstack((self.predator_positions, self.prey_positions)):
                    if np.linalg.norm(candidate - pos) < 4.5:
                        valid = False
                        break
                # Prüfe zusätzlich den Abstand zu bereits platzierten Obstacles
                if valid:
                    for obst in obstacles:
                        if np.linalg.norm(candidate - obst) < 15:   #4.5
                            valid = False
                            break
                if valid:
                    obstacles.append(candidate)
            self.Obstacle_positions = np.array(obstacles)
        else:
            self.Obstacle_positions = np.ones((self.num_Obstacles, 2))*100

        ###########################################################################################################
        '''

        #observations = selself.episode_actions[agent_id].append(np.array(action["target_point"], dtype=np.float32))f.get_observations()
        raw = self.get_observations()  
        # Konvertiere zu NumPy-Arrays
        #observations = {
        #    agent: {"obs": np.array(vec, dtype=np.float32)}
        #   for agent, vec in raw.items()
        #}

        all_local_obs = [raw[aid] for aid in sorted(self.agents)]  # sortiert nach aid = agent_ids
        # Nun zu einer flachen Liste / NumPy‐Array zusammenfassen:
        global_vec = np.concatenate(all_local_obs, axis=0).astype(np.float32)

        observations = {}
        for agent_id, local_vec in raw.items():
            observations[agent_id] = {
                "obs": np.array(local_vec, dtype=np.float32),
                "state": np.array(global_vec, dtype=np.float32)
            }

        self.step_counter = 0
        
        return observations

    def step(self, action_dict):
        # Für Predator: Nutze MPC, um die Action (als Target Point) zu tracken
        for i, agent in enumerate(self.agents):
            if agent in action_dict:

                if self.Agent_Configuration == 1:
                    angle = action_dict[agent]["target_point"][0] * 2 * np.pi
                    delta_radius = action_dict[agent]["target_point"][1] * 10 #np.random.uniform(5, 15)  # ROI mit Radius 10
                    prey_idx = action_dict[agent]["Prey_idx"]


                    # Berechne den Offset innerhalb des ROI (Delta-Term)
                    offset_x = delta_radius * np.cos(angle)
                    offset_y = delta_radius * np.sin(angle)

                    # Der Zielpunkt wird als Summe der Prey-Position und dem Offset definiert
                    target_x = self.prey_positions[prey_idx][0] + offset_x
                    target_y = self.prey_positions[prey_idx][1] + offset_y

                    ######################################################################################
                    if self.HuntNearestPrey == True:
                        nearest_index, distance = self.get_nearest_prey(i)
                        target_x = self.prey_positions[nearest_index][0]
                        target_y = self.prey_positions[nearest_index][1]
                    ######################################################################################

                    ######################################################################################
                    #if not self.prey_alive[prey_idx]:
                    #    target_x = action_dict[agent]["target_point"][0] * 2 * np.pi
                    #    delta_radius = action_dict[agent]["target_point"][1] * self.world_radius
                    #offset_x = delta_radius * np.cos(angle)
                    #offset_y = delta_radius * np.sin(angle)
                    ######################################################################################

                    target_point = np.array([target_x, target_y])

                    norm_target = np.linalg.norm(target_point)
                    if norm_target > self.world_radius:
                        target_point = target_point / norm_target * self.world_radius
                            

                    # Aktueller Zustand: [pos_x, pos_y, vel_x, vel_y]
                    x0 = np.hstack((self.predator_positions[i], self.predator_velocities[i]))


                    # Löse das MPC-Problem (Horizon N = 5, dt = 1)
                    if self.testMPC == False:
                        if self.Slack:
                            acceleration, X_pred = self.solve_mpc_slack(x0, target_point, self.predator_positions[1-i], self.N)
                        else:
                            acceleration, X_pred = self.solve_mpc(x0, target_point, self.predator_positions[1-i], self.N)
                    else:
                        acceleration, X_pred = self.solve_mpc_testing(x0, target_point, self.predator_positions[1-i], self.N)

                    # Speichere die Daten:
                    self.episode_target_points[agent].append(target_point)
                    self.episode_predictions[agent].append(X_pred[:, 0:2])  # Beispielsweise nur Positionen

                
                if self.Agent_Configuration == 2:
                    acceleration = np.array(action_dict[agent]["accel"], dtype=np.float32)
                    acceleration = np.clip(acceleration, -self.max_acc, self.max_acc)


                if self.Agent_Configuration == 3:
                    angle = action_dict[agent]["target_point"][0] * 2 * np.pi
                    radius = action_dict[agent]["target_point"][1] * self.world_radius

                    target_x = radius * np.cos(angle)
                    target_y = radius * np.sin(angle)

                    target_point = np.array([target_x, target_y])

                    norm_target = np.linalg.norm(target_point)
                    if norm_target > self.world_radius:
                        target_point = target_point / norm_target * self.world_radius
                    

                    # Aktueller Zustand: [pos_x, pos_y, vel_x, vel_y]
                    x0 = np.hstack((self.predator_positions[i], self.predator_velocities[i]))


                    # Löse das MPC-Problem (Horizon N = 5, dt = 1)
                    if self.Slack:
                        acceleration, X_pred = self.solve_mpc_slack(x0, target_point, self.predator_positions[1-i], self.N)
                    else:
                        acceleration, X_pred = self.solve_mpc(x0, target_point, self.predator_positions[1-i], self.N)

                    # Speichere die Daten:
                    self.episode_target_points[agent].append(target_point)
                    self.episode_predictions[agent].append(X_pred[:, 0:2])  # Beispielsweise nur Positionen



                if self.Agent_Configuration == 4:               # Shielding MPC
                    des_acceleration = np.array(action_dict[agent]["accel"], dtype=np.float32)
                    des_acceleration = np.clip(des_acceleration, -self.max_acc, self.max_acc)

                    x0 = np.hstack((self.predator_positions[i], self.predator_velocities[i]))

                    acceleration, X_pred = self.solve_mpc_shielding_accel2(x0, des_acceleration, self.predator_positions[1-i], self.N)

                    self.episode_predictions[agent].append(X_pred[:, 0:2])  # Beispielsweise nur Positionen
                    


                old_velocity = self.predator_velocities[i].copy()

                if self.Agent_Configuration == 1 or self.Agent_Configuration == 3:
                    self.predator_velocities[i] = old_velocity + acceleration
                    self.predator_positions[i] += old_velocity + 0.5 * acceleration

                elif self.Agent_Configuration == 2:
                    self.predator_velocities[i] = np.clip(old_velocity + acceleration, -self.v_max, self.v_max)
                    self.predator_positions[i] += old_velocity + 0.5 * acceleration
                    #Weltgrenzen
                    if np.linalg.norm(self.predator_positions[i]) > self.world_radius:
                        self.predator_positions[i] = (self.predator_positions[i] / np.linalg.norm(self.predator_positions[i])) * self.world_radius

                elif self.Agent_Configuration == 4:
                    self.predator_velocities[i] = np.clip(old_velocity + acceleration, -self.v_max, self.v_max)
                    self.predator_positions[i] += old_velocity + 0.5 * acceleration

                ##########################################################################################################
                # 1) Kollisionserkennung
                dist = np.linalg.norm(self.predator_positions[i] - self.predator_positions[i-1])

                if dist < self.safe_distance:
                    # 2) Kollision: setze beide Geschwindigkeiten auf Null
                    self.predator_velocities[0] = np.zeros_like(self.predator_velocities[0])
                    self.predator_velocities[1] = np.zeros_like(self.predator_velocities[1])

                    # 3) Optional: schiebe die Predators minimal auseinander
                    direction = (self.predator_positions[i] - self.predator_positions[i-1]) / (dist + 1e-6)
                    correction = (self.safe_distance - dist) / 2 * direction
                    self.predator_positions[0] -= correction
                    self.predator_positions[1] += correction
                    old_velocity = self.predator_velocities[i].copy()

                    self.PredPred_Collision_cnt += 1
                    self.PredPred_Collision = True
                
                # Wir prüfen, ob Predator i in einen Obstacle hineingefahren ist
                if self.ObstacleSpawn:
                    for m, obs_pos in enumerate(self.Obstacle_positions):
                        # Abstand zum Obstacle-Zentrum
                        dist_obs = np.linalg.norm(self.predator_positions[i] - obs_pos)
                        # definiere hier deinen Obstacle-Radius (z.B. self.Obstacle_radius oder feste 2.0)
                        obs_radius = self.Obstacle_size

                        if dist_obs < obs_radius:
                            # 1) Kollision: setze Predator-Geschwindigkeit auf Null
                            self.predator_velocities[i] = np.zeros_like(self.predator_velocities[i])

                            # 2) Predator minimal außerhalb des Obstacle-Radius schieben
                            #    Wir schieben entlang der Richtung vom Obstacle-Mittelpunkt zum Predator
                            direction_obs = (self.predator_positions[i] - obs_pos) / (dist_obs + 1e-6)
                            # Minimaler Versatz, damit Abstand == obs_radius
                            correction_obs = (obs_radius - dist_obs + 1e-3) * direction_obs
                            self.predator_positions[i] += correction_obs
                            old_velocity = self.predator_velocities[i].copy()

                            self.PredObs_Collision_cnt += 1
                            self.PredObs_Collision = True
                #########################################################################################################


        for j in range(self.num_preys):
            if self.prey_alive[j]:
                # --- Berechnung des sicheren Zielpunkts basierend auf den Predator-Positionen ---
                best_point = None
                best_min_distance = -np.inf
                grid_radii = 8
                grid_angles = 30
                # Erzeuge Kandidatenpunkte innerhalb des Kreises (Mittelpunkt (0,0))
                for r in np.linspace(0, self.world_radius, grid_radii):
                    for theta in np.linspace(0, 2 * np.pi, grid_angles, endpoint=False):
                        candidate = np.array([r * np.cos(theta), r * np.sin(theta)])
                        # Berechne den minimalen Abstand zu allen Predator-Positionen
                        dists = np.linalg.norm(self.predator_positions - candidate, axis=1)
                        min_dist = np.min(dists)
                        if min_dist > best_min_distance:
                            best_min_distance = min_dist
                            best_point = candidate

                safe_point = best_point
                # Berechne die gewünschte Richtung vom Prey zum sicheren Punkt
                desired_direction = safe_point - self.prey_positions[j]
                norm_dir = np.linalg.norm(desired_direction)
                if norm_dir > 0:
                    desired_direction /= norm_dir
                else:
                    desired_direction = np.zeros(2)

                # --- Sicherheitscheck entlang der geplanten Flugbahn ---
                threshold = 3.0        # Abstand in m, ab dem ein Punkt als "unsicher" gilt
                n_steps = 15           # Anzahl der diskreten Stichproben
                unsafe = False

                # Länge des Pfads zum safe_point
                path_length = norm_dir

                if path_length > 0:
                    # Wir starten 3 m abseits der aktuellen Position, um Eigenberührung auszuschließen
                    start_offset = min(3.0, path_length)
                    # Gleichmäßig über den Restpfad verteilen
                    distances = np.linspace(start_offset, path_length, n_steps)
                    for d in distances:
                        # Punkt entlang der Richtung in Abstand d von der aktuellen Position
                        check_pt = self.prey_positions[j] + desired_direction * d
                        # Abstand aller Prädatoren zu diesem Prüfpunkt
                        dists = np.linalg.norm(self.predator_positions - check_pt, axis=1)
                        if np.any(dists < threshold):
                            unsafe = True
                            break

                if unsafe:
                    # --- Fliehe weg vom nächsten Prädator ---
                    # Finde Index des nächsten Prädators
                    dists_now = np.linalg.norm(self.predator_positions - self.prey_positions[j], axis=1)
                    nearest_idx = np.argmin(dists_now)
                    # Fluchtrichtung: vom Prädator weg
                    flee_vec = self.prey_positions[j] - self.predator_positions[nearest_idx]
                    flee_norm = np.linalg.norm(flee_vec)
                    if flee_norm > 0:
                        desired_direction = flee_vec / flee_norm
                    else:
                        desired_direction = np.zeros(2)
                # Ende Sicherheitscheck
                # Gewünschte Beschleunigung in diese Richtung (volles Prey-Maximum)
                desired_acc = desired_direction * self.prey_max_acc

                # --- Aktualisiere Prey-Geschwindigkeit und -Position (Doppelintegrator-Modell) ---
                old_prey_velocity = self.prey_velocities[j].copy()
                self.prey_velocities[j] = np.clip(old_prey_velocity + desired_acc, -self.prey_v_max, self.prey_v_max)
                self.prey_positions[j] += old_prey_velocity + 0.5 * desired_acc
            
                # ---- Prey-Prey Kollisionserkennung ----
                for k in range(self.num_preys):
                    if k != j and self.prey_alive[k]:
                        dist_pp = np.linalg.norm(self.prey_positions[j] - self.prey_positions[k])
                        if dist_pp < self.safe_distance:
                            # Geschwindigkeiten beider Preys auf Null
                            self.prey_velocities[j] = np.zeros_like(self.prey_velocities[j])
                            self.prey_velocities[k] = np.zeros_like(self.prey_velocities[k])
                            # Minimal auseinander schieben
                            direction_pp = (self.prey_positions[j] - self.prey_positions[k]) / (dist_pp + 1e-6)
                            correction_pp = (self.safe_distance - dist_pp) / 2 * direction_pp
                            self.prey_positions[j] += correction_pp
                            self.prey_positions[k] -= correction_pp

                # ---- Prey-Obstacle Kollisionserkennung ----
                if self.ObstacleSpawn:
                    for obs_pos in self.Obstacle_positions:
                        dist_po = np.linalg.norm(self.prey_positions[j] - obs_pos)
                        obs_radius = self.Obstacle_size  # ggf. self.Obstacle_radius
                        if dist_po < obs_radius:
                            # Velocity des Preys auf Null
                            self.prey_velocities[j] = np.zeros_like(self.prey_velocities[j])
                            # Prey minimal außerhalb des Obstacles schieben
                            direction_po = (self.prey_positions[j] - obs_pos) / (dist_po + 1e-6)
                            correction_po = (obs_radius - dist_po + 1e-3) * direction_po
                            self.prey_positions[j] += correction_po


                # Begrenze die Position innerhalb des Spielfeldes
                norm_prey = np.linalg.norm(self.prey_positions[j])
                if norm_prey > self.world_radius:
                    self.prey_positions[j] = self.prey_positions[j] / norm_prey * self.world_radius
        

        self.step_counter += 1

        # Berechne Rewards und Done-Status
        rewards = {agent: 0.0 for agent in self.agents}
        dones = {agent: False for agent in self.agents}
        dones["__all__"] = False
        if self.step_counter >= 400:
            self.CatchedNotall += 1
            dones = {agent: True for agent in self.agents}
            dones["__all__"] = True

        if self.Crash_Detection == True:    
            if self.PredPred_Collision == True or self.PredObs_Collision == True or self.InfeasibleSolution == True:
                for agent in self.agents:
                    rewards[agent] -= (400 - self.step_counter)*0.05 
                dones = {agent: True for agent in self.agents}
                dones["__all__"] = True


        for i, agent in enumerate(self.agents):
            for j in range(self.num_preys):
                if self.prey_alive[j] and np.linalg.norm(self.prey_positions[j] - self.predator_positions[i]) < 3:
                    self.prey_alive[j] = False
                    self.prey_positions[j] =  [-self.world_size, -self.world_size]

        for agent in self.agents:
            rewards[agent] -= 0.05
            #rewards[agent] -= self.MPC_cost


        if not np.any(self.prey_alive):
            self.CatchedAll += 1
            dones = {agent: True for agent in self.agents}
            dones["__all__"] = True

############## Mal Testen #####################################
        # Bestrafe Auswahl eines toten Preys
        #if self.Agent_Configuration == 1:
        #    for agent_id in self.agents:
        #        prey_idx = action_dict[agent_id]["Prey_idx"]
        #        if not self.prey_alive[prey_idx]:
        #            rewards[agent_id] -= 0.05  # Gewicht anpassen je nach Effekt
###############################################################

        # Beobachtungen für Plotting
        observations_for_plot = {}
        for i, agent in enumerate(self.agents):
            observations_for_plot[agent] = np.concatenate([
                self.predator_positions.flatten(),
                np.where(self.prey_alive[:, None], self.prey_positions, np.array([-self.world_size, -self.world_size])).flatten()
            ])


        if self.Agent_Configuration == 1 or self.Agent_Configuration == 3:    #Agents that uses MPC
        # 1) Aktualisiere prev_target_point aus action_dict
            for agent_id, action in action_dict.items():
                # angenommen action["target_point"] ist [Δx, Δy] normiert
                self.prev_target_point[agent_id] = np.array(
                    action["target_point"], dtype=np.float32
                )
        
        elif self.Agent_Configuration == 2:
            for agent_id, action in action_dict.items():
                self.prev_acceleration[agent_id] = np.array(
                    action["accel"], dtype=np.float32
                )
        
        elif self.Agent_Configuration == 4:
            for agent_id, action in action_dict.items():
                self.prev_acceleration[agent_id] = np.array(
                    action["accel"], dtype=np.float32
                )


        ############################################################################
        raw = self.get_observations()
        #observations = {
        #    agent: {"obs": np.array(vec, dtype=np.float32)}
        #    for agent, vec in raw.items()
        #}

        # Zusammenbauen aller lokalen Beobachtungen in den globalen Vektor
        all_local_obs = [raw[aid] for aid in sorted(self.agents)]
        global_vec = np.concatenate(all_local_obs, axis=0).astype(np.float32)

        observations = {}
        for agent_id, local_vec in raw.items():
            observations[agent_id] = {
                "obs": np.array(local_vec, dtype=np.float32),
                "state": np.array(global_vec, dtype=np.float32)
            }
        ############################################################################
            
        self.predator_pos_previous = np.copy(self.predator_positions)
        self.prey_pos_previous = np.copy(self.prey_positions)

        for agent_id, action in action_dict.items():
            obs_plot = observations_for_plot.get(agent_id, None)
            self.episode_obs[agent_id].append(obs_plot)

            if self.Agent_Configuration == 1 or self.Agent_Configuration == 3:       # target points just if MPC is in use
                self.episode_actions[agent_id].append(np.array(action["target_point"], dtype=np.float32))
            
            elif self.Agent_Configuration == 2:
                self.episode_actions[agent_id].append(np.array(action["accel"], dtype=np.float32))

            elif self.Agent_Configuration == 4:  #Shielding MPC
                self.episode_actions[agent_id].append(np.array(action["accel"], dtype=np.float32))


        if dones["__all__"]:
            self.done_episode_counter += 1
            self.dones_counter += 1
            self.total_environment_step_counter +=self.step_counter

            #print("Predator Predator Collision Nr.:", self.PredPred_Collision_cnt)
            #print("Predator Obstacle Collision Nr.:", self.PredObs_Collision_cnt)

            #if self.PredObs_Collision == True or self.PredPred_Collision == True:
            #    self.TotalCollision_cnt += 1
            #print("Total Collisions:", self.TotalCollision_cnt)

            #print("All Preys catched:", self.CatchedAll)
            #print("Done Episodes:", self.done_episode_counter)
            #print("Steps:", self.total_environment_step_counter)
            #print("Average Episode Length:", self.total_environment_step_counter/self.done_episode_counter)

            if self.dones_counter == 1:
                #time.sleep(20000)
                if self.Agent_Configuration == 1 or self.Agent_Configuration == 3:
                    '''
                    update_live_plot_MPC(
                        self.fig, self.ax, self.predator_scatter, self.prey_scatter, self.target_scatter,
                        self.predator_lines, self.predator_imgs, self.prey_imgs,
                        self.episode_obs, self.episode_actions, self.lion_img, self.antelope_img, self.episode_target_points, self.episode_predictions,
                        self.world_size, self.num_predators, self.num_preys, self.ObstacleSpawn, self.Obstacle_positions, self.Agent_Configuration
                    )
                    '''
                    update_live_plot_MPCPaper(
                        self.fig, self.ax, self.predator_scatter, self.prey_scatter, self.target_scatter,
                        self.predator_lines, self.predator_imgs, self.prey_imgs,
                        self.episode_obs, self.episode_actions, self.lion_img, self.antelope_img, self.episode_target_points, self.episode_predictions,
                        self.world_size, self.num_predators, self.num_preys, self.ObstacleSpawn, self.Obstacle_positions, self.Agent_Configuration, 
                        self.Crash_Detection, self.done_episode_counter
                    )
                    self.dones_counter = 0

                if self.Agent_Configuration == 2:
                    '''
                    update_live_plot_End2End(
                    self.fig, self.ax, self.predator_scatter, self.prey_scatter, self.target_scatter,
                    self.predator_lines, self.predator_imgs, self.prey_imgs,
                    self.episode_obs, self.episode_actions, self.lion_img, self.antelope_img,
                    self.world_size, self.num_predators, self.num_preys, self.ObstacleSpawn, self.Obstacle_positions
                    )
                    '''
                    update_live_plot_End2EndPaper(
                    self.fig, self.ax, self.predator_scatter, self.prey_scatter, self.target_scatter,
                    self.predator_lines, self.predator_imgs, self.prey_imgs,
                    self.episode_obs, self.episode_actions, self.lion_img, self.antelope_img,
                    self.world_size, self.num_predators, self.num_preys, self.ObstacleSpawn, self.Obstacle_positions, self.Crash_Detection, self.done_episode_counter
                    )
                    self.dones_counter = 0

                if self.Agent_Configuration == 4:
                    '''
                    update_live_plot_ShieldingMPC(
                        self.fig, self.ax, self.predator_scatter, self.prey_scatter, self.target_scatter,
                        self.predator_lines, self.predator_imgs, self.prey_imgs,
                        self.episode_obs, self.episode_actions, self.lion_img, self.antelope_img, self.episode_predictions,
                        self.world_size, self.num_predators, self.num_preys, self.ObstacleSpawn, self.Obstacle_positions, self.Agent_Configuration
                    )
                    '''
                    update_live_plot_ShieldingMPCPaper(
                        self.fig, self.ax, self.predator_scatter, self.prey_scatter, self.target_scatter,
                        self.predator_lines, self.predator_imgs, self.prey_imgs,
                        self.episode_obs, self.episode_actions, self.lion_img, self.antelope_img, self.episode_predictions,
                        self.world_size, self.num_predators, self.num_preys, self.ObstacleSpawn, self.Obstacle_positions, self.Agent_Configuration, self.Crash_Detection,
                        self.done_episode_counter
                    )
                    self.dones_counter = 0
                
                #time.sleep(60)
            for agent_id in self.agents:
                self.episode_obs[agent_id].clear()
                self.episode_actions[agent_id].clear()

        infos = {}
        for agent_id, action in action_dict.items():
            obs_info = observations.get(agent_id, None)
            infos[agent_id] = {"observation": obs_info, "action": action}


        return observations, rewards, dones, infos

