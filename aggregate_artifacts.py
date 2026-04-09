import os
import json
import uuid
from pathlib import Path
from datetime import datetime

# CONFIGURATION
BASE_DIR = Path(__file__).resolve().parent
GENERATED_MEDIA_DIR = BASE_DIR / "media" / "generated_media"
OUTPUT_REPORT = BASE_DIR / "mapping_summary.json"
OUTPUT_DASHBOARD = BASE_DIR / "instant_mapping_dashboard.html"

def aggregate_vision_data():
    """
    Crawls all existing JSON artifacts and maps them into a unified structure
    without re-running any AI models.
    """
    if not GENERATED_MEDIA_DIR.exists():
        print(f"Error: {GENERATED_MEDIA_DIR} does not exist.")
        return

    print(f"--- Starting Aggregate Mapping in {GENERATED_MEDIA_DIR} ---")
    
    universe = {
        "generated_at": datetime.now().isoformat(),
        "total_jobs_mapped": 0,
        "person_directory": {}, # person_index -> list of occurrences
        "action_frequency": {},
        "emotion_frequency": {},
        "job_index": []
    }

    artifact_files = list(GENERATED_MEDIA_DIR.glob("*.json"))
    
    for artifact_path in artifact_files:
        try:
            with open(artifact_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            job_id = data.get("record_id", artifact_path.stem)
            video_url = data.get("result_video_url")
            
            job_entry = {
                "job_id": job_id,
                "video_url": video_url,
                "timestamp": data.get("generated_at", ""),
                "entities": []
            }
            
            # Map persons across frames in this specific artifact
            person_map = {} # temp map for this job
            
            for frame in data.get("inference_frames", []):
                phase1 = frame.get("phase1_output", {})
                humans = phase1.get("humans", [])
                
                for human in humans:
                    p_idx = human.get("person_index")
                    if p_idx is None: continue
                    
                    # Log unique person data
                    if p_idx not in person_map:
                        person_map[p_idx] = {
                            "person_index": p_idx,
                            "first_seen_time": frame.get("video_time_seconds"),
                            "dominant_emotion": human.get("emotion", "N/A"),
                            "dominant_action": human.get("action", "N/A"),
                            "occurrences": 0
                        }
                    
                    person_map[p_idx]["occurrences"] += 1
                    
                    # Track Global Frequencies
                    action = human.get("action", "N/A")
                    emotion = human.get("emotion", "N/A")
                    universe["action_frequency"][action] = universe["action_frequency"].get(action, 0) + 1
                    universe["emotion_frequency"][emotion] = universe["emotion_frequency"].get(emotion, 0) + 1
            
            # Update the global directory
            job_entry["entities"] = list(person_map.values())
            universe["job_index"].append(job_entry)
            universe["total_jobs_mapped"] += 1
            
            print(f"Mapped Job: {job_id} | Persons Found: {len(person_map)}")

        except Exception as e:
            print(f"Failed to process {artifact_path.name}: {e}")

    # Save Mapping Summary
    with open(OUTPUT_REPORT, 'w', encoding='utf-8') as f:
        json.dump(universe, f, indent=2)

    # Generate Instant HTML Dashboard
    generate_html_dashboard(universe)
    print(f"\n--- DONE ---")
    print(f"Summary Saved: {OUTPUT_REPORT}")
    print(f"Interactive Dashboard Created: {OUTPUT_DASHBOARD}")

def generate_html_dashboard(universe):
    html_template = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Instant Vision Map</title>
        <style>
            body {{ font-family: sans-serif; background: #111; color: #eee; padding: 40px; }}
            .stats {{ display: flex; gap: 20px; margin-bottom: 40px; }}
            .stat-card {{ background: #222; padding: 20px; border-radius: 12px; border: 1px solid #333; flex: 1; }}
            .job-card {{ background: #1a1a1a; margin-bottom: 20px; padding: 20px; border-radius: 12px; border-left: 5px solid #4f46e5; }}
            .entity {{ display: inline-block; background: #333; padding: 5px 15px; border-radius: 20px; margin: 5px; font-size: 0.8em; }}
            h1 {{ color: #4f46e5; }}
            video {{ width: 300px; border-radius: 8px; margin-top: 10px; }}
        </style>
    </head>
    <body>
        <h1>Instant Vision Mapping Dashboard</h1>
        <div class="stats">
            <div class="stat-card"><h3>Jobs Mapped</h3><p>{universe['total_jobs_mapped']}</p></div>
            <div class="stat-card"><h3>Unique Detections</h3><p>{sum(universe['action_frequency'].values())}</p></div>
        </div>
        
        <h2>Processed Jobs & Mapped Entities</h2>
        <div id="jobs">
            {"".join([f'''
                <div class="job-card">
                    <h3>Job ID: {job['job_id']}</h3>
                    <p>Total Mapped Persons: {len(job['entities'])}</p>
                    <div>
                        {"".join([f'<span class="entity">Person {e["person_index"]} | {e["dominant_emotion"]} | {e["dominant_action"]}</span>' for e in job['entities']])}
                    </div>
                    {f'<video controls src="{job["video_url"]}"></video>' if job["video_url"] else ""}
                </div>
            ''' for job in universe["job_index"]])}
        </div>
    </body>
    </html>
    """
    with open(OUTPUT_DASHBOARD, 'w', encoding='utf-8') as f:
        f.write(html_template)

if __name__ == "__main__":
    aggregate_vision_data()
