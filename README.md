# Lab 9 – Collisions

Data analysis for the Experimental Physics for AI lab on carts, collisions and friction
(PASCO Smart Carts, data exported from Capstone).

| Script | Part |
|---|---|
| `newton.py` | 3.1 Newton's second law, mass of the cart |
| `incline.py` | 3.2 Gravity and inclined plane |
| `wall.py` | 3.3 Collisions against the wall |
| `carts.py` | 3.4 Collisions between the two carts |
| `friction.py` | 4 Static and dynamic friction |

`data/` holds the Capstone CSV export of each run (`runNN.csv`), `figures/` the plots and tables.

```
pip install -r requirements.txt
python newton.py
```

Each script reads from `data/` and writes PNG, PDF and CSV files to `figures/`.
