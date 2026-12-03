import os
import sys
from streamlit.testing.v1 import AppTest

print("========================================================")
print("RUNNING END-TO-END AUTOMATED AUDIT OF APP.PY")
print("========================================================\n")

# Test 1: Initialize App & Verify Home Page
print("--- TEST 1: Home Page Loading ---")
at = AppTest.from_file("app.py", default_timeout=30).run()
assert at.sidebar.radio[0].value == "🏠 Home", f"Expected Home, got {at.sidebar.radio[0].value}"
print("PASS: App initialized on Home page. Sidebar radio:", at.sidebar.radio[0].value)

# Test 2: Proceed to Detection Button
print("\n--- TEST 2: Proceed to Detection Button ---")
proceed_btn = [b for b in at.button if "Proceed to Detection" in b.label][0]
proceed_btn.click().run(timeout=30)
assert at.sidebar.radio[0].value == "🔍 Detection", f"Expected Detection, got {at.sidebar.radio[0].value}"
print("PASS: Successfully navigated to Detection page. Sidebar radio:", at.sidebar.radio[0].value)

# Test 3: Analyze Image without uploading/selecting an image
print("\n--- TEST 3: Validation without Image ---")
at.session_state.active_image = None
at.run(timeout=30)
analyze_btn = [b for b in at.button if "Analyze Image" in b.label][0]
analyze_btn.click().run(timeout=30)
warnings = [w.value for w in at.warning]
print("Warning triggered when clicking without image:", warnings)
assert any("upload an image or select a sample case" in str(w) for w in warnings), "Validation warning missing!"
print("PASS: Image validation correctly prevented inference.")

# Test 4: Select Sample Image & Run TriFuse-SV Prediction
print("\n--- TEST 4: TriFuse-SV Prediction Workflow ---")
at.radio(key="input_mode_radio").set_value("Select Preloaded Sample Case").run(timeout=30)
at.selectbox(key="sample_select_box").set_value("benign3.jpg").run(timeout=30)
print("Sample image selected: benign3.jpg")

at.radio(key="config_radio_choice").set_value("TriFuse-SV Feature Fusion Ensemble").run(timeout=30)

analyze_btn = [b for b in at.button if "Analyze Image" in b.label][0]
analyze_btn.click().run(timeout=30)

assert at.sidebar.radio[0].value == "📊 Results", f"Expected Results page, got {at.sidebar.radio[0].value}"
print("PASS: Inference succeeded and navigated to Results page!")
last_res = at.session_state.last_result
print("Prediction:", last_res["prediction"])
print("Malignant prob:", f"{last_res['malignant_prob']*100:.2f}%")
print("Benign prob:", f"{last_res['benign_prob']*100:.2f}%")
print("Processing time:", f"{last_res['processing_time']:.3f}s")
assert last_res["prediction"] in ["BENIGN", "MALIGNANT"]

# Test 5: Analyze Another Image Button
print("\n--- TEST 5: Analyze Another Image Button ---")
another_btn = [b for b in at.button if "Analyze Another Image" in b.label][0]
another_btn.click().run(timeout=30)
assert at.sidebar.radio[0].value == "🔍 Detection", f"Expected Detection, got {at.sidebar.radio[0].value}"
print("PASS: Successfully navigated back to Detection page.")

# Test 6: EfficientNetB0 + TTA Prediction Workflow
print("\n--- TEST 6: EfficientNetB0 + TTA Prediction Workflow ---")
at.radio(key="input_mode_radio").set_value("Select Preloaded Sample Case").run(timeout=30)
at.selectbox(key="sample_select_box").set_value("melignant1.jpg").run(timeout=30)
print("Sample image selected: melignant1.jpg")

at.radio(key="config_radio_choice").set_value("EfficientNetB0 with Test-Time Augmentation").run(timeout=30)

analyze_btn = [b for b in at.button if "Analyze Image" in b.label][0]
analyze_btn.click().run(timeout=30)

assert at.sidebar.radio[0].value == "📊 Results", f"Expected Results page, got {at.sidebar.radio[0].value}"
print("PASS: TTA Inference succeeded and navigated to Results page!")
last_res = at.session_state.last_result
print("TTA Prediction:", last_res["prediction"])
print("TTA Malignant prob:", f"{last_res['malignant_prob']*100:.2f}%")
print("TTA Benign prob:", f"{last_res['benign_prob']*100:.2f}%")
print("TTA Individual Views:", list(last_res["individual_probs"].keys()))
assert len(last_res["individual_probs"]) == 4

# Test 7: Navigate to About Project
print("\n--- TEST 7: About Project Page ---")
at.sidebar.radio[0].set_value("ℹ️ About Project").run(timeout=30)
assert at.sidebar.radio[0].value == "ℹ️ About Project"
print("PASS: Navigated to About Project.")

# Test 8: Navigate to Performance Page and use bottom button
print("\n--- TEST 8: Performance Page & Navigation Button ---")
at.sidebar.radio[0].set_value("📈 Performance").run(timeout=30)
assert at.sidebar.radio[0].value == "📈 Performance"
print("PASS: Navigated to Performance Page.")
perf_btn = [b for b in at.button if "Go to Detection Page" in b.label][0]
perf_btn.click().run(timeout=30)
assert at.sidebar.radio[0].value == "🔍 Detection"
print("PASS: Performance page button successfully returned to Detection!")

print("\n========================================================")
print("ALL 8 END-TO-END AUTOMATED TESTS PASSED WITH 100% SUCCESS!")
print("========================================================")
