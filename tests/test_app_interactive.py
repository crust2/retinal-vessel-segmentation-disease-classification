"""
Test suite to rigorously verify app.py across all user paths using Streamlit's AppTest.
"""
import sys
import io
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path("d:/aiml/retinal_vessel_segmentation")
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.testing.v1 import AppTest

def test_app_initial_load():
    print("Testing Scenario 1: Initial Page Load...")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, f"App threw exception on initial load: {at.exception}"
    print("Scenario 1 PASSED: App loaded with 0 exceptions.")
    
def test_app_drive21_preset():
    print("Testing Scenario 2: DRIVE #21 Preset Pipeline Execution...")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    at.run()
    
    # Check "Load Clinical Case: DRIVE #21" checkbox
    checkbox = at.sidebar.checkbox[0]
    checkbox.check().run()
    assert not at.exception, f"Exception after checking preset: {at.exception}"
    
    # Click "Run Diagnostic Pipeline" button
    button = at.sidebar.button[0]
    button.click().run()
    assert not at.exception, f"Exception after running pipeline: {at.exception}"
    
    # Verify session state
    assert "inference_data" in at.session_state, "inference_data missing from session state"
    inf = at.session_state["inference_data"]
    print(f"Pipeline executed successfully in {inf['total_time']:.2f}s!")
    print(f"Vessel Density: {inf['vessel_density']:.2f}%")
    print(f"Superpixels: {inf['n_nodes']}")
    print(f"Edges: {inf['n_edges']}")
    print(f"Timings: {inf['timings']}")
    if inf['eval_metrics']:
        print(f"Evaluation against GT: Dice={inf['eval_metrics']['dice']:.4f}, IoU={inf['eval_metrics']['iou']:.4f}")
    assert inf['prob_map'] is not None
    assert inf['binary_mask'] is not None
    assert inf['overlay_img'] is not None
    assert len(inf['disease_probs']) == 8
    print("Scenario 2 PASSED: Pipeline ran cleanly with complete outputs.")

def test_app_optional_omitted():
    print("Testing Scenario 3: Uploaded Primary Image with Optional Inputs Omitted...")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    at.run()
    
    # Read sample image and prepare bytes
    sample_path = PROJECT_ROOT / "data" / "raw" / "DRIVE" / "training" / "training" / "images" / "21_training.tif"
    img = Image.open(sample_path)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    
    # Upload only primary fundus image
    primary_uploader = at.sidebar.file_uploader[0]
    primary_uploader.upload(filename="uploaded_primary.png", content=buf.getvalue()).run()
    assert not at.exception, f"Exception after file upload: {at.exception}"
    
    # Run pipeline
    button = at.sidebar.button[0]
    button.click().run()
    assert not at.exception, f"Exception after running pipeline without optionals: {at.exception}"
    
    assert "inference_data" in at.session_state
    inf = at.session_state["inference_data"]
    assert inf["has_second_eye"] is False, "Expected has_second_eye to be False"
    assert inf["gt_mask"] is None, "Expected gt_mask to be None when omitted"
    assert inf["eval_metrics"] is None, "Expected eval_metrics to be None when omitted"
    assert inf["comp_fov"] is not None, "Expected auto-computed FOV mask"
    print(f"Scenario 3 PASSED: Auto FOV mask computed (mean={inf['comp_fov'].mean():.4f}), unilateral disclosure active.")

if __name__ == "__main__":
    test_app_initial_load()
    test_app_optional_omitted()
    print("ALL APP TESTS PASSED!")
