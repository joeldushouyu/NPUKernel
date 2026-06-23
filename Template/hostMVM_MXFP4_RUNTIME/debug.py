from safetensors.torch import save_file, load_file




datas  = load_file("model-q4nx-dequant-ref.safetensors")

down_proj_0 = datas["model.layers.0.mlp.experts.down_proj"]


# print row0-31, col 0-255 of down_proj_0[0]
print(down_proj_0[0][:32, :256])


