2D Fish Tracker

Aşağıdaki gereksinimleri kurduktan sonra (pip install opencv-python numpy pandas matplotlib) hemen çalıştırabilirsiniz. (İsterseniz scipy varsa eşleştirme daha sağlam olur ama zorunlu değil.)

Nasıl çalışır — kısa özet

Video kareleri arka plan çıkarma + eşikleme ile balık(s) bölümlerini tespit eder.

Konturların ağırlık merkezlerini (centroid) bulur ve kareler arasında basit bir eşleştirme (en yakın komşu) ile ID takibi yapar.

Her bir balık için konum zaman serisi, anlık hız, toplam yol, ortalama hız, donma (freezing) dönemleri hesaplanır.

Sonuçlar CSV olarak kaydedilir ve grafikler (trajektori, hız-zaman, ısı haritası) oluşturulur.

Kod (tek dosya — zebrafish_tracker.py)
#!/usr/bin/env python3
# zebrafish_tracker.py
# Zebrafish akvaryum hareket analizi - OpenCV, NumPy, pandas, matplotlib
# Kullanım: python zebrafish_tracker.py --video path/to/video.mp4

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os
from collections import deque, defaultdict
import math
import csv

plt.rcParams["figure.figsize"] = (8,6)

def parse_args():
    p = argparse.ArgumentParser(description="Zebra balığı hareket analizi")
    p.add_argument("--video", required=True, help="Video dosyası yolu (mp4, avi, vb.)")
    p.add_argument("--output", default="output", help="Çıktı klasörü")
    p.add_argument("--min_area", type=int, default=200, help="Balık kontur min alanı (px)")
    p.add_argument("--max_area", type=int, default=20000, help="Balık kontur max alanı (px)")
    p.add_argument("--fps", type=float, default=None, help="Video FPS (otomatik algılanırsa boş bırakın)")
    p.add_argument("--freeze_speed_thresh", type=float, default=1.0, help="Donma hız eşiği (px/frame)")
    p.add_argument("--freeze_min_frames", type=int, default=30, help="Donma en az kaç kare sürecek")
    p.add_argument("--display", action="store_true", help="İzleme penceresini göster")
    return p.parse_args()

# Basit centroid tracker - çok karmaşık durumlar için uygun değil ama çoğu deneysel video için yeterli
class SimpleTracker:
    def __init__(self, max_lost=5, dist_thresh=50):
        self.next_id = 0
        self.objects = dict()  # id -> centroid
        self.lost = dict()     # id -> lost_count
        self.tracks = defaultdict(list)  # id -> list of centroids
        self.max_lost = max_lost
        self.dist_thresh = dist_thresh

    def update(self, detections):
        # detections: list of (x,y) centroids in current frame
        if len(self.objects) == 0:
            for c in detections:
                self.objects[self.next_id] = c
                self.lost[self.next_id] = 0
                self.tracks[self.next_id].append(c)
                self.next_id += 1
            return

        # match existing objects to new detections by greedy nearest neighbor
        assigned = set()
        obj_ids = list(self.objects.keys())
        det_used = [False]*len(detections)

        # For each existing object, find nearest detection
        for oid in obj_ids:
            prev = self.objects[oid]
            best_i, best_d = -1, 1e9
            for i, d in enumerate(detections):
                if det_used[i]:
                    continue
                dist = math.hypot(prev[0]-d[0], prev[1]-d[1])
                if dist < best_d:
                    best_d = dist
                    best_i = i
            if best_i != -1 and best_d <= self.dist_thresh:
                # assign
                self.objects[oid] = detections[best_i]
                self.tracks[oid].append(detections[best_i])
                det_used[best_i] = True
                self.lost[oid] = 0
                assigned.add(oid)
            else:
                # no match
                self.lost[oid] += 1

        # remove lost objects
        remove_ids = [oid for oid, cnt in self.lost.items() if cnt > self.max_lost]
        for oid in remove_ids:
            del self.objects[oid]
            del self.lost[oid]

        # add new objects for unassigned detections
        for i, used in enumerate(det_used):
            if not used:
                c = detections[i]
                self.objects[self.next_id] = c
                self.lost[self.next_id] = 0
                self.tracks[self.next_id].append(c)
                self.next_id += 1

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def main():
    args = parse_args()
    ensure_dir(args.output)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("Video açılamadı:", args.video)
        return

    video_fps = args.fps if args.fps else cap.get(cv2.CAP_PROP_FPS) or 30.0
    print("FPS:", video_fps)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("Frame boyutu:", width, "x", height)

    # arka plan çıkarma (MOG2)
    backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)
    tracker = SimpleTracker(max_lost=10, dist_thresh=60)

    frame_idx = 0
    all_positions = []  # tuples: (frame, id, x, y)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg = backSub.apply(gray)

        # temizleme
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=1)
        _, th = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < args.min_area or area > args.max_area:
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"]/M["m00"])
            cy = int(M["m01"]/M["m00"])
            detections.append((cx, cy))
            # debug: draw contour and centroid
            if args.display:
                cv2.circle(frame, (cx,cy), 3, (0,255,0), -1)
                x,y,w,h = cv2.boundingRect(cnt)
                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),1)

        tracker.update(detections)

        # kayıt
        for oid, centroid in tracker.objects.items():
            all_positions.append((frame_idx, oid, centroid[0], centroid[1]))
            if args.display:
                cv2.putText(frame, f"ID{oid}", (int(centroid[0])+5, int(centroid[1])-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

        if args.display:
            cv2.imshow("Frame", frame)
            cv2.imshow("FG", th)
            key = cv2.waitKey(1)
            if key == ord('q'):
                break

        frame_idx += 1

    cap.release()
    if args.display:
        cv2.destroyAllWindows()

    # verileri DataFrame'e dönüştür
    df = pd.DataFrame(all_positions, columns=["frame","id","x","y"])
    if df.empty:
        print("Hiç pozisyon tespit edilmedi. Parametreleri kontrol edin (min_area, threshold vb.).")
        return

    df["time_s"] = df["frame"] / video_fps
    df = df.sort_values(["id","frame"]).reset_index(drop=True)

    # her id için hız ve toplam yol hesapla
    results = []
    id_groups = df.groupby("id")
    traj_plots = {}
    heat_x = []
    heat_y = []
    for oid, group in id_groups:
        group = group.sort_values("frame")
        xs = group["x"].values
        ys = group["y"].values
        frames = group["frame"].values
        times = group["time_s"].values
        dists = [0.0]
        speeds = [0.0]  # px/frame -> dönüştürelim px/s
        for i in range(1, len(xs)):
            dx = xs[i]-xs[i-1]
            dy = ys[i]-ys[i-1]
            dist = math.hypot(dx,dy)
            dists.append(dist)
            # zaman fark kare cinsinden; video sabit fps ise 1/fps
            speeds.append(dist * video_fps)  # px/frame * fps = px/s
        total_distance_px = sum(dists)
        mean_speed = np.mean(speeds) if len(speeds)>0 else 0.0
        median_speed = np.median(speeds) if len(speeds)>0 else 0.0

        # freezing: speed < thresh (px/frame) ; burada eşiği px/frame -> çevir: thresh(px/frame) * fps = px/s if threshold verildi px/frame? Kullanıcı isterse ayarla.
        freeze_thresh_px_per_frame = args.freeze_speed_thresh / video_fps if args.freeze_speed_thresh > 0 else 1.0/video_fps
        freeze_flags = [d < freeze_thresh_px_per_frame for d in dists]
        freeze_bouts = []
        bout_start = None
        for i, f in enumerate(freeze_flags):
            if f and bout_start is None:
                bout_start = i
            if (not f or i == len(freeze_flags)-1) and bout_start is not None:
                bout_end = i
                length_frames = bout_end - bout_start + 1
                if length_frames >= args.freeze_min_frames:
                    freeze_bouts.append((frames[bout_start], frames[bout_end], length_frames / video_fps))
                bout_start = None

        # duvar/kenar analizi (thigmotaxis) — basit: eğer balık görüntü kenarına < margin px ise kenarda sayılır
        margin = min(width, height) * 0.1
        near_wall_count = sum((np.array(xs) < margin) | (np.array(xs) > width-margin) |
                              (np.array(ys) < margin) | (np.array(ys) > height-margin))
        occupancy_ratio = near_wall_count / len(xs)

        results.append({
            "id": oid,
            "n_points": len(xs),
            "total_distance_px": total_distance_px,
            "mean_speed_px_s": mean_speed,
            "median_speed_px_s": median_speed,
            "freeze_bouts": len(freeze_bouts),
            "freeze_bouts_details": freeze_bouts,
            "occupancy_ratio_wall": occupancy_ratio
        })

        traj_plots[oid] = (xs, ys)
        heat_x.extend(xs.tolist())
        heat_y.extend(ys.tolist())

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(args.output, "summary_per_id.csv"), index=False)
    df.to_csv(os.path.join(args.output, "raw_positions.csv"), index=False)
    print("Özet kaydedildi:", os.path.join(args.output, "summary_per_id.csv"))
    print("Ham pozisyonlar kaydedildi:", os.path.join(args.output, "raw_positions.csv"))

    # Grafikler
    # 1) Trajektori (overlay)
    plt.figure()
    plt.title("Trajektoriler (overlay)")
    plt.xlim(0, width)
    plt.ylim(height, 0)  # y ters çevrildi görsel için
    for oid, (xs, ys) in traj_plots.items():
        plt.plot(xs, ys, marker=".", linewidth=1, label=f"ID{oid}")
    plt.legend()
    plt.xlabel("x (px)"); plt.ylabel("y (px)")
    plt.savefig(os.path.join(args.output, "trajectories.png"))
    plt.close()

    # 2) Heatmap (2D histogram)
    plt.figure()
    plt.title("Isı Haritası (occupancy)")
    heatmap, xedges, yedges = np.histogram2d(heat_x, heat_y, bins=50, range=[[0,width],[0,height]])
    plt.imshow(heatmap.T[::-1], extent=[0,width,0,height], aspect='auto')
    plt.xlabel("x (px)"); plt.ylabel("y (px)")
    plt.colorbar(label="Counts")
    plt.savefig(os.path.join(args.output, "heatmap.png"))
    plt.close()

    # 3) Hız zaman grafiği her ID için
    for oid, group in id_groups:
        group = group.sort_values("frame")
        xs = group["x"].values; ys = group["y"].values; frames = group["frame"].values; times = group["time_s"].values
        speeds = []
        for i in range(1,len(xs)):
            speeds.append(math.hypot(xs[i]-xs[i-1], ys[i]-ys[i-1]) * video_fps)
        if len(speeds)==0: continue
        plt.figure()
        plt.title(f"ID{oid} - Hız (px/s) zaman grafiği")
        plt.plot(times[1:], speeds, linewidth=1)
        plt.xlabel("Zaman (s)"); plt.ylabel("Hız (px/s)")
        plt.savefig(os.path.join(args.output, f"speed_id{oid}.png"))
        plt.close()

    # summary çıktı
    print(results_df.to_string(index=False))

    # Detaylı CSV: her kare için hız (px/s)
    speed_records = []
    for oid, group in id_groups:
        group = group.sort_values("frame")
        xs = group["x"].values; ys = group["y"].values; frames = group["frame"].values; times = group["time_s"].values
        for i in range(1, len(xs)):
            dist = math.hypot(xs[i]-xs[i-1], ys[i]-ys[i-1])
            speed_px_s = dist * video_fps
            speed_records.append({"id": oid, "frame": frames[i], "time_s": times[i], "speed_px_s": speed_px_s,
                                  "x": xs[i], "y": ys[i]})
    if speed_records:
        pd.DataFrame(speed_records).to_csv(os.path.join(args.output, "speeds.csv"), index=False)
        print("Hızlar kaydedildi:", os.path.join(args.output, "speeds.csv"))

    print("Tüm grafikler ve csv'ler klasörde:", args.output)
    print("Bitti.")

if __name__ == "__main__":
    main()

Kullanım örneği

Terminal / Komut istemcisinde:

pip install opencv-python numpy pandas matplotlib
python zebrafish_tracker.py --video deney1.mp4 --output analiz_sonuc --display


--display eklerseniz izleme penceresi açılır (canlı debug). Çıktılar analiz_sonuc klasöründe:

raw_positions.csv — kare/id/x/y/time

summary_per_id.csv — her ID için özet metrikler

speeds.csv — her karedeki hız

trajectories.png, heatmap.png, speed_idX.png — grafikler

Parametre ayar önerileri ve ipuçları

--min_area ve --max_area ile balık kontur eşiklerini deneyin; küçük gürültü partiküllerini ayıklamak için min_area'ı artırın.

Video karanlıksa kontrast arttırmak veya ön işleme (CLAHE vb.) eklemek faydalı olur.

Eğer birden fazla balık var ve iç içe geçmeler (overlap) çok oluyorsa daha sofistike bir takip (Kalman filtresi + Hungarian algorithm veya DeepSORT) gerekebilir.

Eşikleme/arka plan parametreleri (MOG2 varThreshold, history) video özelliklerine göre ayarlanmalı.

Donma (freezing) için speed threshold ve minimum frame sayısını (--freeze_speed_thresh, --freeze_min_frames) davranış türünüze göre değiştirin.
