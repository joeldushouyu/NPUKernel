from safetensors import safe_open

# Step 1: Load the tensor
path = "../raw_images.safetensors"
with safe_open(path, framework="numpy") as f:
    image = f.get_tensor("image_2")  # uint8 tensor

# Step 2: Write raw bytes directly (no NumPy header)
with open("image_2.uint8.bin", "wb") as f_out:
    f_out.write(image.tobytes())

print("✅ Wrote 'image_2.uint8.bin' as raw uint8 binary.")
