# Video Upload, Processing & Artifact Flowchart

This document illustrates the end-to-end lifecycle of a video once it is uploaded to the system, focusing on the parallel AI inference paths and the persistent person mapping that enables detailed data extraction.

## 1. High-Level System Flow

```mermaid
flowchart TD
    A["🌐 User Uploads File via Web UI"] --> B{"Media Classification"}
    B -->|"Image"| C["Image Detection Pipeline"]
    B -->|"Video"| D["Video Job Initialization"]
    
    subgraph START ["Initialization"]
        D --> D1["Save source to media/source_videos/"]
        D1 --> D2["Create Job Record (Pending)"]
        D2 --> D3["Spawn Background Worker Thread"]
        D3 --> D4["↩️ Immediate Redirect to Status Page"]
    end
    
    subgraph BG ["⚙️ Background Processing Thread"]
        D4 -.-> L["process_video_job()"]
        L --> M["CV2: Open Video & Calc Stride"]
        M --> FEED["Loop: Frame Feed"]
        FEED --> SAMP{"Sampled Frame?"}
        SAMP -->|"No (Stride Skip)"| INHERIT["Inherit Previous Detections"]
        SAMP -->|"Yes"| INF["Run run_phase1_pipeline()"]
        
        subgraph INF_DET ["Hierarchical Inference"]
            INF --> P1["YOLO: Detect Objects & Humans"]
            P1 --> P2["Haar: Detect Faces"]
            P2 --> P3["Link Faces to Humans (Spatial)"]
            P3 --> P4["CNN/ViT: Analyze Emotion per Face"]
            P1 --> P5["EfficientNet: Analyze Human Action"]
        end
        
        INF_DET --> TRACK["assign_video_person_tracks()"]
        TRACK --> MAP["Map IDs to Person Context"]
        INHERIT --> ANNO["cv2: Draw Annotations"]
        MAP --> ANNO
        ANNO --> WRITE["Writer: Save Result Frame"]
        WRITE --> PROGRESS["Update DB Progress"]
        PROGRESS --> FEED
    end
    
    subgraph ARTIFACT ["📦 Finalization"]
        FEED -->|EOF| FIN["Release Resources"]
        FIN --> JSON["Generate JSON Artifact"]
        JSON --> COMP["Update Job (Completed)"]
    end
    
    COMP --> DONE["✅ UI: Result Available"]
```

## 2. Hierarchical Mapping (Person-Centric)
The core value of the processing is how it maps disparate AI results into a single human identity.

```mermaid
flowchart LR
    subgraph SENSORS ["AI Sensors"]
        Y["YOLO Body"]
        H["Haar Face"]
        E["Emotion Model"]
        A["Action Model"]
    end

    subgraph ENTITY ["Person Mapping"]
        ID["Persistent Person Index (e.g. Person 1)"]
    end

    Y -->|Spatial Match| H
    H -->|Input Crop| E
    Y -->|Input Crop| A
    
    E -->|Mapped To| ID
    A -->|Mapped To| ID
    H -->|Mapped To| ID
    Y -->|Mapped To| ID
```

## 3. Artifact Structure Detail

The `.json` artifact generated at the end is organized to allow "mapping without reprocessing."

```mermaid
flowchart TD
    subgraph ART ["📄 JSON Artifact"]
        direction TB
        V["Version & Schema"]
        M["Model Manifest (Audit Trail)"]
        P["Processing Metadata (FPS, Resolution)"]
        F["Inference Frames (The Core Data)"]
    end

    subgraph FRAME ["Each Inference Frame"]
        T["Timestamp & Index"]
        D["Detections List"]
        subgraph HUMAN ["Human Data Entry"]
            B["Bounding Box"]
            PID["Person Index"]
            ES["Emotion Summary"]
            AS["Action Summary"]
            FL["Face Linkage ID"]
        end
    end

    F --> FRAME
    D --> HUMAN
```
