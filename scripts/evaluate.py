#!/usr/bin/env python3
"""Evaluate independent test predictions; labels are read ONLY here."""
import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--predictions', required=True)
    p.add_argument('--labels', default=str(Path(__file__).resolve().parents[1] / 'data/contigs/3000/test/labels.csv'))
    p.add_argument('--classes', default=str(Path(__file__).resolve().parents[1] / 'checkpoints/phatcl_3000_cv_final/family_classes.json'))
    p.add_argument('--output-dir', default=str(Path(__file__).resolve().parents[1] / 'checkpoints/phatcl_3000_cv_final'))
    a=p.parse_args()
    output=Path(a.output_dir); output.mkdir(parents=True,exist_ok=True)
    pred=pd.read_csv(a.predictions, dtype={'contig_id':str})
    lab=pd.read_csv(a.labels, dtype={'contig_id':str,'phage_id':str})
    for df,cols,name in [(pred,['contig_id','predicted_family'],'predictions'),(lab,['contig_id','phage_id','family'],'labels')]:
        missing=set(cols)-set(df.columns)
        if missing: raise ValueError(f'{name} missing columns: {missing}')
        if df['contig_id'].duplicated().any(): raise ValueError(f'Duplicate contig_id in {name}')
    if set(pred.contig_id)!=set(lab.contig_id):
        raise ValueError('Prediction IDs and label IDs do not match exactly')
    classes=json.loads(Path(a.classes).read_text())
    if not set(lab.family).issubset(classes) or not set(pred.predicted_family).issubset(classes):
        raise ValueError('Labels or predictions contain families outside model classes')
    merged=pred.merge(lab[['contig_id','phage_id','family']],on='contig_id',validate='one_to_one')
    merged=merged.rename(columns={'family':'true_family'})
    merged['correct']=merged.predicted_family.eq(merged.true_family)
    merged.to_csv(output/'independent_test_predictions_labeled.csv',index=False)
    y=merged.true_family; yp=merged.predicted_family
    metrics={
        'ACC':float(accuracy_score(y,yp)),
        'Precision':float(precision_score(y,yp,average='macro',labels=classes,zero_division=0)),
        'Recall':float(recall_score(y,yp,average='macro',labels=classes,zero_division=0)),
        'Macro_F1':float(f1_score(y,yp,average='macro',labels=classes,zero_division=0)),
        'n_test_contigs':int(len(merged)),
        'n_test_genomes':int(merged.phage_id.nunique())
    }
    (output/'independent_test_metrics.json').write_text(json.dumps(metrics,indent=2))
    pd.DataFrame(confusion_matrix(y,yp,labels=classes),index=classes,columns=classes).to_csv(output/'independent_test_confusion_matrix.csv')
    (output/'independent_test_classification_report.txt').write_text(classification_report(y,yp,labels=classes,zero_division=0))
    print(json.dumps(metrics,indent=2))
    print('Results:',output)

if __name__=='__main__':
    main()
