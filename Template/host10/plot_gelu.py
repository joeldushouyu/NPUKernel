# help me plot the data in gelu_tanh_avx256_output.csv
# x, y
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("./host10/gelu_tanh_avx512_output.csv")
plt.plot(data["x"], data["gelu(x)"], label="GELU(x)")
plt.plot(data["x"], data["gelu_ref(x)"], label="GELU_REF(x)", linestyle="--")
plt.xlabel("x")
plt.ylabel("y")
plt.title("GELU Tanh AVX512 Output")
plt.legend()
plt.show()