import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.animation import FuncAnimation, FFMpegWriter
import time
import cv2

def update_live_plot_End2EndPaper(fig, ax, predator_scatter, prey_scatter, target_scatter, predator_lines, predator_imgs, prey_imgs,
                     obs, target_points, lion_img, antelope_img, world_size, num_predators, num_preys, ObstacleSpawn, Obstacle_positions, CrashDetect, Dones):
    """
    Live-Plot & Speicherung als Video
    """
    def update(t):

        # Entferne alle bisherigen Hindernis-Patches
        for patch in ax.patches[:]:
            if getattr(patch, 'is_obstacle', False):
                patch.remove()

            
        current_obs_agent_1 = obs["agent_1"][t]
        current_obs_agent_2 = obs["agent_2"][t]

        
        prey_data_start = 2 * num_predators
        prey_positions = current_obs_agent_1[prey_data_start:].reshape(num_preys, 2)
        predator_positions = [
            current_obs_agent_1[:2],
            current_obs_agent_2[2:4]
        ]


        predator_scatter.set_data([p[0] for p in predator_positions], [p[1] for p in predator_positions])
        prey_scatter.set_data(prey_positions[:, 0], prey_positions[:, 1])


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

                # Plot obstacles, falls ObstacleSpawn True ist

        if ObstacleSpawn:
            for obstacle in Obstacle_positions:
                # Erstelle einen Kreis (Circle) an der Hindernisposition mit Radius 1
                circle = plt.Circle((obstacle[0], obstacle[1]), 1, color='gray', fill=True, alpha=0.5)
                # Kennzeichne den Kreis, damit du ihn später entfernen kannst
                circle.is_obstacle = True  
                ax.add_patch(circle)

        '''   
        if ObstacleSpawn == True and CrashDetect == True:
            #ax.set_title("Guided MPC; Obstacles & Collision Detection", fontsize=14)
            ax.set_title("End-to-End; Layout 3)", fontsize=14)
        if ObstacleSpawn == True and CrashDetect == False:
            #ax.set_title("Guided MPC; Obstacles & No Collision Detection", fontsize=14)
            ax.set_title("End-to-End; Layout 2)", fontsize=14)
        if ObstacleSpawn == False:
            #ax.set_title("Guided MPC; No Obstacles & No Collision Detection", fontsize=14)
            ax.set_title("End-to-End; Layout 1)", fontsize=14)
        '''
        return [predator_scatter, prey_scatter] + predator_imgs + prey_imgs


    if len(obs["agent_1"]) <= 170:
    #if Dones <= 20:
        # Erzeuge Animation
        ani = FuncAnimation(fig, update, frames=len(obs["agent_1"]), interval=150, blit=False)

        # --------- NEU: Stellschrauben für Geschwindigkeit & Qualität ----------
        VIDEO_FPS = 8        # kleiner als 10 => langsameres Video
        DPI = 300 #300            # höhere Auflösung (100-300 üblich)
        CRF = "14"           # 18 sehr gut, 20-23 gut, höher = kleiner/unscharfer
        PRESET = "slow"      # ultrafast ... veryslow; langsamer = bessere Qualität/Kompression

        # Speicherpfad für das Video
        writer = FFMpegWriter(
            fps=VIDEO_FPS,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-crf", CRF, "-preset", PRESET]
        )
        ani.save(f"/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/MARLlibAnimation/End2End_{Dones}.mp4",
                writer=writer, dpi=DPI)

        save_path = f"/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/MARLlibAnimation/End2End_{Dones}.mp4"

        # 2) Playback

        def play_video(path, fps=VIDEO_FPS):  # NEU: dieselben FPS wie beim Encoding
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
        play_video(save_path, fps=VIDEO_FPS)

        time.sleep(5)
