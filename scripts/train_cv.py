from phatcl_pipeline import *
if __name__ == '__main__':
    a = make_parser('PhaTCL shared-graph five-fold CV').parse_args()
    device, Model, out_dir = setup(a)
    ref = load_reference(a, device)
    print('Preflight: verifying five genome-disjoint folds...')
    for fold in range(1, 6):
        tr, va = load_fold_indices(a, ref, fold)
        print(f'fold{fold}: train={len(tr)} val={len(va)} PASS')
    run_cv(a, ref, device, Model, out_dir)
