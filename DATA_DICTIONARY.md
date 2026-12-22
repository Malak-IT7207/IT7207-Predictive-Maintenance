# Workshop readings

Each row describes one synthetic observation. Field names are case sensitive. The input must contain exactly these six keys.

| JSON key | Values | Meaning |
|---|---|---|
| Type | L, M or H | Product quality category |
| Air temperature [K] | finite number | Ambient temperature in kelvin |
| Process temperature [K] | finite number | Process temperature in kelvin |
| Rotational speed [rpm] | finite number | Revolutions per minute |
| Torque [Nm] | finite number | Rotational torque in newton metres |
| Tool wear [min] | finite number | Tool use in minutes |

The saved encoder expands Type into Type_H, Type_L and Type_M. The remaining five values follow in table order, without scaling. Numeric strings are converted to floats. The checks do not enforce physical ranges.

Machine failure is the binary target. 1 means failure in this record and 0 means no failure. UDI and Product ID identify records. TWF, HDF, PWF, OSF and RNF describe failure modes. None of these fields enter the model.

The exported Original Index is the zero-based CSV row position, excluding the header. Model Score is the raw logistic output. Predicted Class equals 1 for scores at or above 0.30. Model Version and Threshold identify the client configuration. Example response times are in milliseconds.
