# Local evidence

These measurements use the code at 4fc5d89. The MiniLM runs used 527 and 50 candidates per type, respectively, clipped to each partition's size. The N=50 run changed no unweighted top-five ranking in the 175-step evaluation. The 527 run was repeated with byte-identical predictions, metrics, coverage audit, comparison and diagnostics. Wall times are specific to one machine and exclude model initialization.

The full benchmark test independently recomputes 57 × 9 metric values from saved rankings using vectorized arithmetic. The data and both model files are external. Only the aggregate results and model/input identifiers are tracked. The output folder for a new run is separate from this reference snapshot.
