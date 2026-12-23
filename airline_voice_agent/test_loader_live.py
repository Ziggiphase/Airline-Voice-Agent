import tempfile
import os
from benchmark.afriswitch_loader import load_afriswitch_samples

def test_live():
    print("Streaming 2 Yoruba samples from HuggingFace...")
    # Use a temporary directory to save the extracted WAV files
    with tempfile.TemporaryDirectory() as tmp_dir:
        samples = load_afriswitch_samples(
            language_pairs=["yo"], 
            output_dir=tmp_dir, 
            max_samples_per_pair=2
        )
        
        for sample in samples:
            print("\n---")
            print(f"Sample ID:  {sample.sample_id}")
            print(f"Language:   {sample.language_pair}")
            print(f"Transcript: {sample.reference_transcript}")
            print(f"Audio Path: {sample.audio_path}")
            print(f"File size:  {os.path.getsize(sample.audio_path)} bytes")
            print("---")

if __name__ == "__main__":
    test_live()
