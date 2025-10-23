import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg  # Zum Laden von Bildern
import matplotlib.animation as animation
import time
import cv2  # für das Playback

def update_live_plot_MPC(fig, ax, predator_scatter, prey_scatter, target_scatter, predator_lines, predator_imgs, prey_imgs,
                     obs, actions, lion_img, antelope_img, target_points, predictions_MPC, world_size, num_predators, num_preys, ObstacleSpawn, Obstacle_positions, Agent_config):
    """
    Aktualisiert den Live-Plot und speichert diesen als Video.
    Es wird eine innere Update-Funktion definiert, die von FuncAnimation verwendet wird.
    """
    def update_frame(t):
        
        # removing of previous obstacles
        for patch in ax.patches[:]:
            if getattr(patch, 'is_obstacle', False):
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
        #current_targets = np.array([target_points["agent_1"][t], target_points["agent_2"][t]])
        #target_scatter.set_data(current_targets[:, 0], current_targets[:, 1])
    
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

        '''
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
        '''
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
    
        # Erzeuge die Animation mit FuncAnimation und speichere sie direkt als Video
    ani = animation.FuncAnimation(fig, update_frame, frames=len(obs["agent_1"]), interval=150, blit=False)
    if Agent_config == 1: #Guided MPC
        ani.save("/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/MARLlibAnimation/GuidedMPC.mp4", writer="ffmpeg", fps=10)
        save_path = "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/MARLlibAnimation/GuidedMPC.mp4"
    
    elif Agent_config == 3: #Global Target Point MPC tracking
        ani.save("/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/MARLlibAnimation/GlobalTargetPointMPC.mp4", writer="ffmpeg", fps=10)
        save_path = "/home/ime/Max Studt/PredPreyMARLlib/PredPreyMARL/MARLlibAnimation/GlobalTargetPointMPC.mp4"

    # 2) Playback
    def play_video(path, fps=10):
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
    play_video(save_path, fps=10)