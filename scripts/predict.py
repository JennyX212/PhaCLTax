from phatcl_pipeline import *
if __name__ == '__main__':
    a = make_parser('PhaTCL preprocessed independent test query-only prediction').parse_args()
    device, Model, out_dir = setup(a)
    ref = load_reference(a, device)
    run_test(a, ref, device, Model, out_dir)
