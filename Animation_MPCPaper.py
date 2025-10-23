'''
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg  # Zum Laden von Bildern
import matplotlib.animation as animation
from matplotlib.animation import FFMpegWriter  # NEU
import time
import cv2  # für das Playback
import os

def update_live_plot_MPCPaper(fig, ax, predator_scatter, prey_scatter, target_scatter, predator_lines, predator_imgs, prey_imgs,
                     obs, actions, lion_img, antelope_img, target_points, predictions_MPC, world_size, num_predators, num_preys, ObstacleSpawn, Obstacle_positions, Agent_config):
    """
    Aktualisiert den Live-Plot und speichert diesen als Video.
    Es wird eine innere Update-Funktion definiert, die von FuncAnimation verwendet wird.
    """

    # === NEU: fester runder Clip-Path für die Welt: Kreis um (0,0) mit Radius 20 m ===
    if not hasattr(ax, "_world_clip_circle") or getattr(ax._world_clip_circle, "axes", None) is None:
        world_clip_circle = plt.Circle((0.0, 0.0), 20.0, fill=False, visible=False)  # nur als Clip-Path
        ax.add_patch(world_clip_circle)      # muss im Axes sein, damit der Transform stimmt
        ax._world_clip_circle = world_clip_circle

    def update_frame(t):
        
        # removing of previous obstacles
        for patch in ax.patches[:]:
            # === NEU: zusätzlich alte Prey-Ringe entfernen
            if getattr(patch, 'is_obstacle', False) or getattr(patch, 'is_prey_range', False):
                patch.remove()

        current_obs_agent_1 = obs["agent_1"][t]
        current_obs_agent_2 = obs["agent_2"][t]
        
        # Extrahiere die Predatoren- und Beutepositionen für diesen Zeitpunkt
        prey_data_start = 2 * num_predators
        prey_positions = current_obs_agent_1[prey_data_start:].reshape(num_preys, 2)
        
        predator_positions = [
            current_obs_agent_1[:2],
            current_obs_agent_2[2:4]
        ]
    
        # Plotze die Positionen
        predator_scatter.set_data([p[0] for p in predator_positions],
                                    [p[1] for p in predator_positions])
        prey_scatter.set_data(prey_positions[:, 0], prey_positions[:, 1])
    
        # Update der Zielpunkte
        current_targets = np.array([target_points["agent_1"][t], target_points["agent_2"][t]])
        target_scatter.set_data(current_targets[:, 0], current_targets[:, 1])
    
        # Update der Bilder
        for j, predator_img in enumerate(predator_imgs):
            predator_img.set_extent([
                predator_positions[j][0] - 1, predator_positions[j][0] + 1,
                predator_positions[j][1] - 1, predator_positions[j][1] + 1
            ])
    
        for j, prey_img in enumerate(prey_imgs):
            prey_img.set_extent([
                prey_positions[j, 0] - 1, prey_positions[j, 0] + 1,
                prey_positions[j, 1] - 1, prey_positions[j, 1] + 1
            ])

        # === NEU: Prey-Ringe (R=10 m) zeichnen und am Welt-Kreis (R=20 m, Zentrum 0,0) clippen
        for j in range(num_preys):
            cx, cy = prey_positions[j, 0], prey_positions[j, 1]
            ring = plt.Circle((cx, cy), 10.0, fill=False, linestyle='--', linewidth=1.8)
            ring.is_prey_range = True
            ring.set_clip_path(ax._world_clip_circle)   # bündig am runden Spielfeldrand abgeschnitten
            ax.add_patch(ring)

        
        # Entferne alte Prediction-Linien
        for line in ax.lines[:]:
            if line.get_label() is not None and "Prediction" in line.get_label():
                line.remove()
    
        # Zeichne die prädizierten Trajektorien als Linien
        for idx, agent in enumerate(["agent_1", "agent_2"]):
            if agent in predictions_MPC and len(predictions_MPC[agent]) > t:
                traj = predictions_MPC[agent][t]
                if traj.shape[0] != 2:
                    traj = traj.T
                traj_to_plot = traj[:, 1:]  # Überspringe den ersten Zustand
                ax.plot(traj_to_plot[0, :], traj_to_plot[1, :], 'k--', linewidth=2, label=f"Prediction {agent}")
                
        
        # Plot obstacles, falls ObstacleSpawn True ist
        if ObstacleSpawn:
            for obstacle in Obstacle_positions:
                # Erstelle einen Kreis (Circle) an der Hindernisposition mit Radius 1
                circle = plt.Circle((obstacle[0], obstacle[1]), 1, color='gray', fill=True, alpha=0.5)
                # Kennzeichne den Kreis, damit du ihn später entfernen kannst
                circle.is_obstacle = True  
                ax.add_patch(circle)
    
        #return [predator_scatter, prey_scatter, target_scatter]
        return [predator_scatter, prey_scatter]
    
    if len(obs["agent_1"]) <= 50:
        ani = animation.FuncAnimation(fig, update_frame, frames=len(obs["agent_1"]), interval=150, blit=False)

        # --- Video-Parameter ---
        VIDEO_FPS = 8              # vorher 10 → langsamer
        PLAYBACK_FPS = VIDEO_FPS   # konsistent abspielen
        DPI = 200                  # höher = schärfer (Datei wird größer)
        # Qualitäts-Optionen:
        # - CRF: 18 ≈ visuell lossless, 20-23 gut, 28 schlechter/kleiner
        # - preset: "slow" gibt Encoder mehr Zeit -> bessere Qualität bei gleicher Größe
        writer = FFMpegWriter(
            fps=VIDEO_FPS,
            codec="libx264",
            bitrate=6000,  # kbps; kann man auch weglassen und nur CRF nutzen
            extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow"]
        )

        # --- Pfad mit Zeitstempel (wie zuvor gefixt) ---
        import os, time
        stamp = time.strftime("%Y%m%d-%H%M%S")
        outdir = "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/MARLlibAnimation"
        os.makedirs(outdir, exist_ok=True)

        if Agent_config == 1:  # Guided MPC
            save_path = os.path.join(outdir, f"GuidedMPC_{stamp}.mp4")
        elif Agent_config == 3:  # Global Target Point MPC tracking
            save_path = os.path.join(outdir, f"GlobalTargetPointMPC_{stamp}.mp4")
        else:
            save_path = os.path.join(outdir, f"Animation_{stamp}.mp4")

        # --- Speichern mit höherem DPI & besserem Encoder ---
        ani.save(save_path, writer=writer, dpi=DPI)

        # --- Playback mit denselben FPS wie das Video ---
        def play_video(path, fps=PLAYBACK_FPS):
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                print(f"Fehler: Video {path} konnte nicht geöffnet werden.")
                return
            delay = int(1000 / fps)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                cv2.imshow("Playback", frame)
                if cv2.waitKey(delay) & 0xFF == ord("q"):
                    break
            cap.release()
            cv2.destroyAllWindows()

        print("Starte Videowiedergabe (q zum Abbrechen)…")
        play_video(save_path, fps=PLAYBACK_FPS)
        '''

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg  # Zum Laden von Bildern (falls genutzt)
import matplotlib.animation as animation
from matplotlib.animation import FFMpegWriter
import cv2  # für das Playback

def update_live_plot_MPCPaper(fig, ax, predator_scatter, prey_scatter, target_scatter, predator_lines, predator_imgs, prey_imgs,
                     obs, actions, lion_img, antelope_img, target_points, predictions_MPC, world_size, num_predators, num_preys, ObstacleSpawn, Obstacle_positions, Agent_config, CrashDetect, DoneEpisodes):
    """
    Aktualisiert den Live-Plot und speichert zwei Videos:
      1) 'voll'  : mit Prediction-Trajektorien, Prey-Kreisen (R=10m) und Target-Points
      2) 'clean' : ohne diese Overlays
    """

    if len(obs["agent_1"]) <= 60:
        # === runder Clip-Path für die Welt: Kreis um (0,0) mit Radius 20 m ===
        if not hasattr(ax, "_world_clip_circle") or getattr(ax._world_clip_circle, "axes", None) is None:
            world_clip_circle = plt.Circle((0.0, 0.0), 20.0, fill=False, visible=False)  # nur als Clip-Path
            ax.add_patch(world_clip_circle)      # muss im Axes sein, damit der Transform stimmt
            ax._world_clip_circle = world_clip_circle

        # ========== Fabrik für Update-Funktion mit/ohne Overlays ==========
        def make_update_frame(show_overlays: bool):
            def update_frame(t):
                # Entferne vorherige Hindernisse UND Prey-Ringe
                for patch in ax.patches[:]:
                    if getattr(patch, 'is_obstacle', False) or getattr(patch, 'is_prey_range', False):
                        patch.remove()

                current_obs_agent_1 = obs["agent_1"][t]
                current_obs_agent_2 = obs["agent_2"][t]
                
                # Extrahiere die Predatoren- und Beutepositionen für diesen Zeitpunkt
                prey_data_start = 2 * num_predators
                prey_positions = current_obs_agent_1[prey_data_start:].reshape(num_preys, 2)
                
                predator_positions = [
                    current_obs_agent_1[:2],
                    current_obs_agent_2[2:4]
                ]
            
                # Plotze die Positionen
                predator_scatter.set_data([p[0] for p in predator_positions],
                                        [p[1] for p in predator_positions])
                prey_scatter.set_data(prey_positions[:, 0], prey_positions[:, 1])
            
                # >>> NEU: Scatter nach vorne
                predator_scatter.set_zorder(5)
                prey_scatter.set_zorder(5)

                # Update der Bilder (Icons)
                for j, predator_img in enumerate(predator_imgs):
                    predator_img.set_extent([
                        predator_positions[j][0] - 1, predator_positions[j][0] + 1,
                        predator_positions[j][1] - 1, predator_positions[j][1] + 1
                    ])
                    
                    # >>> NEU: Icons nach vorne
                    predator_img.set_zorder(5)
            
                for j, prey_img in enumerate(prey_imgs):
                    prey_img.set_extent([
                        prey_positions[j, 0] - 1, prey_positions[j, 0] + 1,
                        prey_positions[j, 1] - 1, prey_positions[j, 1] + 1
                    ])
                    
                    # >>> NEU: Icons nach vorne
                    prey_img.set_zorder(5)

                # Target Points (nur wenn Overlays an)
                if show_overlays:
                    current_targets = np.array([target_points["agent_1"][t], target_points["agent_2"][t]])
                    target_scatter.set_data(current_targets[:, 0], current_targets[:, 1])
                else:
                    target_scatter.set_data([], [])

                
                # Prey-Ringe (nur wenn Overlays an)
                if show_overlays:
                    for j in range(num_preys):
                        cx, cy = prey_positions[j, 0], prey_positions[j, 1]
                        #ring = plt.Circle((cx, cy), 10.0, fill=False, linestyle='--', linewidth=1.8)
                        ring = plt.Circle((cx, cy), 10.0,
                                            fill=True,
                                            facecolor="red",
                                            edgecolor="darkred",
                                            linewidth=1.5,
                                            alpha=0.1,
                                            zorder=0)   # transparent, damit darunter noch sichtbar bleibt
                        ring.is_prey_range = True
                        ring.set_clip_path(ax._world_clip_circle)   # bündig am runden Spielfeldrand abgeschnitten
                        ax.add_patch(ring)
                
                '''
                if Agent_config == 1:
                    if ObstacleSpawn == True and CrashDetect == True:
                        #ax.set_title("Guided MPC; Obstacles & Collision Detection", fontsize=14)
                        ax.set_title("ROI-guided learning; Layout 3)", fontsize=14)
                    if ObstacleSpawn == True and CrashDetect == False:
                        #ax.set_title("Guided MPC; Obstacles & No Collision Detection", fontsize=14)
                        ax.set_title("ROI-guided learning; Layout 2)", fontsize=14)
                    if ObstacleSpawn == False:
                        #ax.set_title("Guided MPC; No Obstacles & No Collision Detection", fontsize=14)
                        ax.set_title("ROI-guided learning; Layout 1)", fontsize=14)
                elif Agent_config == 3:
                    ax.set_title("Global Target Point MPC tracking", fontsize=14)
                else:
                    ax.set_title("PredPrey Simulation", fontsize=14)
                '''

                # Prediction-Linien: alte immer entfernen
                for line in ax.lines[:]:
                    if line.get_label() is not None and "Prediction" in line.get_label():
                        line.remove()
                # Neue nur zeichnen, wenn Overlays an
                if show_overlays:
                    for idx, agent in enumerate(["agent_1", "agent_2"]):
                        if agent in predictions_MPC and len(predictions_MPC[agent]) > t:
                            traj = predictions_MPC[agent][t]
                            if traj.shape[0] != 2:
                                traj = traj.T
                            traj_to_plot = traj[:, 1:]  # Überspringe den ersten Zustand
                            ax.plot(traj_to_plot[0, :], traj_to_plot[1, :], 'k:', linewidth=2, label=f"Prediction {agent}")

                # Hindernisse (falls aktiv)
                if ObstacleSpawn:
                    for obstacle in Obstacle_positions:
                        circle = plt.Circle((obstacle[0], obstacle[1]), 1, color='gray', fill=True, alpha=0.5)
                        circle.is_obstacle = True  
                        ax.add_patch(circle)
            
                # Artists zurückgeben – target_scatter nur, wenn genutzt
                if show_overlays:
                    return [predator_scatter, prey_scatter, target_scatter]
                else:
                    return [predator_scatter, prey_scatter]
            return update_frame
        # ================== Ende Fabrik ==================

        # ---------- Encoder-/Video-Settings ----------
        VIDEO_FPS = 8
        DPI = 300
        writer = FFMpegWriter(
            fps=VIDEO_FPS,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-crf", "14", "-preset", "slow"]
        )

        # ---------- Pfade ----------
        stamp = time.strftime("%Y%m%d-%H%M%S")
        outdir = "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/MARLlibAnimation"
        os.makedirs(outdir, exist_ok=True)

        if Agent_config == 1:  # Guided MPC
            save_path_full  = os.path.join(outdir, f"GuidedMPC_{DoneEpisodes}.mp4")
            save_path_clean = os.path.join(outdir, f"GuidedMPC_clean_{DoneEpisodes}.mp4")
        elif Agent_config == 3:  # Global Target Point MPC tracking
            save_path_full  = os.path.join(outdir, f"GlobalTargetPointMPC_{DoneEpisodes}.mp4")
            save_path_clean = os.path.join(outdir, f"GlobalTargetPointMPC_clean_{DoneEpisodes}.mp4")
        else:
            save_path_full  = os.path.join(outdir, f"Animation_{DoneEpisodes}.mp4")
            save_path_clean = os.path.join(outdir, f"Animation_clean_{DoneEpisodes}.mp4")

        # ---------- ANIMATION A: mit Overlays ----------
        ani_full = animation.FuncAnimation(fig, make_update_frame(show_overlays=True),
                                        frames=len(obs["agent_1"]), interval=150, blit=False)
        ani_full.save(save_path_full, writer=writer, dpi=DPI)

        # ---------- ANIMATION B: clean (ohne Overlays) ----------
        ani_clean = animation.FuncAnimation(fig, make_update_frame(show_overlays=False),
                                            frames=len(obs["agent_1"]), interval=150, blit=False)
        ani_clean.save(save_path_clean, writer=writer, dpi=DPI)

        # 2) Playback (hier spiele ich das 'volle' Video ab; ändere auf save_path_clean, wenn gewünscht)
        def play_video(path, fps=VIDEO_FPS):
            """Spielt ein Video mit OpenCV ab und beendet beim Drücken von 'q'."""
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                print(f"Fehler: Video {path} konnte nicht geöffnet werden.")
                return
            delay = int(1000 / fps)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                cv2.imshow("Playback", frame)
                if cv2.waitKey(delay) & 0xFF == ord("q"):
                    break
            cap.release()
            cv2.destroyAllWindows()

        print("Starte Videowiedergabe (q zum Abbrechen)…")
        play_video(save_path_full, fps=VIDEO_FPS)
        # Optional zusätzlich:
        # play_video(save_path_clean, fps=VIDEO_FPS)
