"""Save per-observation arrays (transformed y, residuals, fitted, BLUPs) used by the figure script."""
import pickle, sys
import Code_S1_transformation_reml as s1
long = s1.read_workbook(sys.argv[1])
out = {}
for t in ["CTT", "D2G", "HKW"]:
    df = s1.load_trait(long, t)
    _, arr = s1.analyse_trait(df, t, keep_arrays=True)
    out[t] = dict(raw=df, arrays=arr)
pickle.dump(out, open(sys.argv[2], "wb"))
