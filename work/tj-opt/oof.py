# Reuse the original, reviewed FreDN notebook definitions without rerunning its backtest.
from pathlib import Path
import json

folder = Path(__file__).resolve().parent
book = json.loads((folder.parents[1]/'outputs/FreDN-TJ-P7.ipynb').read_text())
for i in (1,3,4,5,6):
    code = ''.join(book['cells'][i]['source'])
    exec(compile(code, f'original-notebook-cell-{i}', 'exec'), globals())

def fold(start_date, stop_date):
    cutoff = (pd.Timestamp(start_date)-times[0]).days
    end = (pd.Timestamp(stop_date)-times[0]).days
    a, _ = cohort(0, cutoff, True)
    b, _ = cohort(cutoff, end, False)
    assert len(b)==86
    fit_set, _ = tensors(a, cutoff)
    val_set, spread = tensors(b, cutoff)
    model = new_model(False)
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    loader = DataLoader(fit_set, batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    for epoch in range(1, EPOCHS+1):
        loss = train_epoch(model, loader, opt)
        if epoch%5 == 0:
            print(f'{start_date} model epoch {epoch} frequency loss {loss:.5f}',flush=True)
        opt.param_groups[0]['lr']=.002*.5**(epoch-1)
    center, _ = scale(load, cutoff)
    p = predict(model, val_set)*spread+center
    y = load[b[:, None]+np.arange(WIDTH)]
    np.savez_compressed(folder/f'oof-{start_date}.npz',origin=times[b].to_numpy(dtype='datetime64[ns]'),
                        prediction=p.astype('float32'),actual=y.astype('float32'),
                        station=np.array([s[2] for s in series]),
                        source_file=np.array([s[0] for s in series]),
                        target=np.array([s[1] for s in series]),voltage_kv=voltage)
    print('Completed',start_date,len(a),len(b),flush=True)

for start,end in [('2024-07-01','2024-10-01'),('2024-10-01','2025-01-01')]:
    if not (folder/f'oof-{start}.npz').exists():
        fold(start,end)
