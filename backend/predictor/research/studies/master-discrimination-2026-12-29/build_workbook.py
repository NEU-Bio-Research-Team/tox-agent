"""Format the verified CSV artefacts as one filterable workbook."""
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
NAVY = '14283E'
TEAL = '086875'
PALE = 'E9F3F5'
INK = '20374D'
GRAY = '526676'
GREEN = 'DDF2E5'
WHITE = 'FFFFFF'

BOOK = OUT/'Master_Discrimination_Ranking.xlsx'
COL_NAMES = {
    'dataset':'Dataset', 'cohort':'Cohort ID', 'protocol':'Protocol', 'split':'Split',
    'model':'Model / configuration', 'auroc':'AUROC', 'ap':'AP', 'macro_ap':'Macro AP',
    'auroc_rank':'Rank AUROC', 'ap_rank':'Rank AP', 'local_auroc_rank':'Local rank AUROC',
    'auroc_ci_low':'AUROC 95% CI low', 'auroc_ci_high':'AUROC 95% CI high',
    'auroc_ranked_n':'AUROC rows ranked', 'ap_ranked_n':'AP rows ranked',
    'n_molecules':'Molecules', 'n_labelled':'Labelled molecule–task pairs',
    'n_positive':'Positive molecule–task pairs', 'n_models':'Models per fold',
    'n_folds':'Folds', 'n_seeds':'Seeds', 'valid_tasks':'Valid tasks', 'source':'Source in workspace',
    'checkpoint':'Checkpoint path / registry entry', 'checkpoint_status':'Checkpoint status',
    'metric_origin':'Metric origin', 'notes':'Notes',
}
DECIMALS = {
    'auroc','ap','mean_seed_auroc','mean_seed_ap','seed_sd_auroc','logged_auroc',
    'auroc_ci_low','auroc_ci_high','reference_auroc','f1','accuracy','threshold',
    'sensitivity','specificity','delta','lo','hi','mean_fold_auroc','mean_fold_val_auroc',
    'tox21_macro_auroc','tox21_macro_ap','herg_auroc','herg_ap','joint_unweighted','joint_beta3','score',
}
PROFILES = {
    'master_discrimination':['dataset','cohort','auroc_rank','ap_rank','model','auroc','ap',
                             'n_molecules','protocol','split','checkpoint_status'],
    'checkpoint_runs':['dataset','cohort','fold','auroc_rank','ap_rank','model','seed','auroc','ap','checkpoint','source'],
    'checkpoint_inventory':['availability','model','discrimination_status','dataset','cohort','auroc','ap','checkpoint'],
    'leaderboard':['dataset','cohort','metric','model','score','n_models_ranked','n_molecules','checkpoint_status'],
    'per_task_discrimination':['dataset','cohort','task','model','auroc','ap','n_labelled','n_positive'],
}
SHEETS = [
    ('Leaders','leaderboard'), ('Master ranking','master_discrimination'), ('Checkpoint runs','checkpoint_runs'),
    ('Checkpoint inventory','checkpoint_inventory'), ('Per task','per_task_discrimination'),
    ('Archive and diagnostics','archive_diagnostics'), ('Paired comparisons','paired_comparisons'),
    ('Recorded dualhead','recorded_dualhead_ranking'), ('Validation checks','validation_checks'),
]


def color(s):
    return PatternFill('solid', fgColor=s)


def label(col):
    return COL_NAMES.get(col,col.replace('_',' ').capitalize())


def spreadsheet_cell(cell,value,col):
    cell.value=value
    if isinstance(value,str) and value[:1] in ('=','+','-','@'):
        cell.data_type='s'
    if value is not None and col in DECIMALS and isinstance(value,(int,float)):
        cell.number_format='0.0000'
    elif value is not None and col in ('bytes','parameters','train_n'):
        cell.number_format='#,##0'
    if col in ('source','checkpoint') and isinstance(value,str) and ' | ' not in value and '://' not in value:
        if not Path(value).is_absolute() and (ROOT/value).is_file():
            cell.hyperlink='../'+value
            cell.font=Font(color=TEAL,underline='single')


def add_table(book,name,frame,key):
    cols=PROFILES.get(key,[])
    tracked=[c for c in cols if c in frame]
    frame=frame[tracked+[c for c in frame if c not in tracked]]
    sheet=book.create_sheet(name)
    sheet.sheet_view.showGridLines=False
    sheet.sheet_properties.tabColor=TEAL if name in ('Leaders','Master ranking','Local ranking') else '667B89'
    sheet.append([label(c) for c in frame])
    for cell in sheet[1]:
        cell.fill=color(NAVY)
        cell.font=Font(color=WHITE,bold=True)
        cell.alignment=Alignment(vertical='center',wrap_text=True)
    sheet.row_dimensions[1].height=30
    values=frame.astype(object).where(pd.notna(frame),None)
    for i,row in enumerate(values.itertuples(index=False,name=None),2):
        for j,(c,v) in enumerate(zip(frame,row,strict=True),1):
            cell=sheet.cell(i,j)
            spreadsheet_cell(cell,v,c)
            if i%2==0:
                cell.fill=color('F0F5F7')
            if c in ('auroc_rank','ap_rank','local_auroc_rank') and v==1:
                cell.fill=color(GREEN)
                cell.font=Font(bold=True,color='15543F')
    for j,c in enumerate(frame,1):
        if c in ('source','checkpoint','evidence','inventory_aliases','notes'):
            width=62
        elif c in ('model','protocol','cohort','checkpoint_status','discrimination_status','aggregation'):
            width=35
        elif c in ('dataset','split','metric'):
            width=13
        else:
            width=min(31,max(12,len(label(c))+2))
        sheet.column_dimensions[get_column_letter(j)].width=width
    sheet.freeze_panes='C2'
    sheet.auto_filter.ref=sheet.dimensions
    sheet.print_title_rows='1:1'
    return sheet


def start_sheet(book,info):
    sheet=book.active
    sheet.title='Start here'
    sheet.sheet_view.showGridLines=False
    sheet.sheet_properties.tabColor=NAVY
    for col,width in [('A',4),('B',28),('C',36),('D',39),('E',30),('F',15)]:
        sheet.column_dimensions[col].width=width
    sheet.merge_cells('B2:F2')
    c=sheet['B2']
    c.value='MASTER DISCRIMINATION RANKING'
    c.fill=color(NAVY)
    c.font=Font(size=20,color=WHITE,bold=True)
    c.alignment=Alignment(vertical='center',indent=1)
    sheet.row_dimensions[2].height=42
    sheet.merge_cells('B3:F3')
    sheet['B3']='SMILESGNN · Tổng hợp kết quả đã có trong workspace · 2026-12-29'
    sheet['B3'].font=Font(size=12,color=GRAY)
    sheet.row_dimensions[3].height=23
    cards=[('Cấu hình × cohort',info['master']),('Cohort',info['cohorts']),
           ('Checkpoint tại chỗ',info['checkpoints_local']),('Dòng có AP',info['ap_ranks'])]
    for j,(title,value) in enumerate(cards,2):
        c=sheet.cell(5,j,title)
        c.fill=color(PALE)
        c.font=Font(bold=True,color=TEAL)
        c.alignment=Alignment(vertical='center')
        v=sheet.cell(6,j,value)
        v.fill=color(PALE)
        v.font=Font(bold=True,size=18,color=INK)
    sheet.row_dimensions[5].height=24
    sheet.row_dimensions[6].height=29
    sheet.merge_cells('B8:F8')
    sheet['B8']='Cách đọc bảng'
    sheet['B8'].font=Font(size=14,bold=True,color=TEAL)
    guide=[
        ('Leaders','Mô hình đứng đầu theo từng cohort và từng metric. Cột số dòng xếp hạng cho biết độ phủ của AUROC hoặc AP.'),
        ('Master ranking','Lọc Cohort ID trước khi so điểm. Hạng AUROC và AP đặt lại trong mỗi cohort. Điểm bằng nhau dùng cùng hạng.'),
        ('Local ranking','Các cấu hình có trọng số checkpoint hoặc trọng số thành viên tại chỗ. Hạng nội bộ nằm ở Local rank AUROC.'),
        ('Checkpoint runs','Chi tiết từng seed hoặc fold, kèm hạng trong cùng cohort và fold. Các run v3–v6 có thể chỉ còn file dự đoán.'),
        ('Checkpoint inventory','Đường dẫn, tình trạng trọng số và lý do checkpoint pretrain, smoke hoặc bản cũ chưa có điểm discrimination.'),
        ('Per task','AUROC, AP, số nhãn hợp lệ và số dương theo endpoint khi nguồn có đủ dữ liệu.'),
        ('Archive and diagnostics','Điểm lưu trong registry, phép đổi cách viết SMILES, ClinTox raw và ensemble cũ chưa đối chiếu được đúng tập mẫu.'),
        ('Paired comparisons','Chênh AUROC và bootstrap đã ghi trong các phân tích trước. Cột scope cho biết giao thức đánh giá.'),
    ]
    for i,(name,description) in enumerate(guide,9):
        link=sheet.cell(i,2,name)
        link.hyperlink=f"#'{name}'!A1"
        link.font=Font(bold=True,color=TEAL,underline='single')
        sheet.merge_cells(start_row=i,start_column=3,end_row=i,end_column=6)
        c=sheet.cell(i,3,description)
        c.alignment=Alignment(wrap_text=True,vertical='center')
        c.font=Font(color=INK)
        sheet.row_dimensions[i].height=31
    sheet.merge_cells('B18:F18')
    sheet['B18']='Giao thức và nguồn'
    sheet['B18'].font=Font(size=14,bold=True,color=TEAL)
    notes=[
        'AUROC là diện tích dưới ROC. AP là average precision. Với Tox21, cả hai lấy macro trên các assay có nhãn hợp lệ. Ô trống là metric chưa có.',
        'CV hERG và Tox21 trên train dùng trung bình giữa các fold. CTS5 lấy pooled prediction trên 5 fold. Phân hoạch ban đầu và phân hoạch lại có hạng riêng.',
        'Điểm frozen test và hERG ngoài là kết quả lịch sử. Bảng sử dụng log, metric và xác suất đã lưu. Các ensemble seed giữ cách lấy trung bình xác suất của báo cáo gốc.',
        'ClinTox paper split raw và CTS5 là hai giao thức. Điểm 0,9993 của checkpoint phục vụ ClinTox nằm trong mục chẩn đoán định dạng.',
        'Các cột source trỏ tới file gốc. build_data.py tạo các bảng CSV. build_workbook.py tạo workbook từ CSV đã kiểm.',
    ]
    for i,note in enumerate(notes,19):
        sheet.merge_cells(start_row=i,start_column=2,end_row=i,end_column=6)
        c=sheet.cell(i,2,note)
        c.alignment=Alignment(wrap_text=True,vertical='center')
        c.font=Font(color=INK)
        sheet.row_dimensions[i].height=30
    sheet.freeze_panes='B9'


def main():
    info=json.loads((OUT/'build_summary.json').read_text())
    book=Workbook()
    start_sheet(book,info)
    counts={}
    for name,key in SHEETS:
        file=OUT/f'{key}.csv'
        if not file.exists():
            continue
        data=pd.read_csv(file)
        add_table(book,name,data,key)
        counts[name]=len(data)
        if key=='master_discrimination':
            local=data[data.local_auroc_rank.notna()].sort_values(['dataset','cohort','local_auroc_rank','model'])
            add_table(book,'Local ranking',local,key)
            counts['Local ranking']=len(local)
    temp=BOOK.with_suffix('.pending.xlsx')
    book.save(temp)
    checked=load_workbook(temp,read_only=True,data_only=True)
    for name,count in counts.items():
        assert checked[name].max_row==count+1,(name,count)
    checked.close()
    temp.replace(BOOK)
    print(BOOK.name,counts)


if __name__=='__main__':
    main()
