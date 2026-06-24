import numpy as np
import pandas as pd

curl = np.load('motor_limits/right_curl_limits.npy')
tension = np.load('motor_limits/right_tension_limits.npy')

df = pd.DataFrame(
    [curl, tension],
    index=["Curl", "Tension"]
)

df.columns = range(1, len(df.columns) + 1)

print(df.to_string())