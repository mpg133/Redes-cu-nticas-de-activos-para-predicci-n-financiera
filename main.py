"""main.py — Pipeline QRC+QNA: fases 0–4.

Argumentos útiles
-----------------
--no-plots   No genera ni guarda ningún gráfico (acelera mucho la ejecución).
--cache      Guarda los outputs de las fases 0-2 en un fichero pickle y los
             reutiliza en ejecuciones posteriores si el fichero existe.
             Borrar results/cache_phases_012.pkl para forzar recomputación.
--cache3     Guarda los outputs de las fases 0-3.5 en un fichero pickle y los
             reutiliza en ejecuciones posteriores si el fichero existe.
             Permite ejecutar solo la fase 4. Implica --cache.
             Borrar results/cache_phases_03.pkl para forzar recomputación.
--show       Intenta mostrar gráficos en pantalla además de guardarlos.
"""
from __future__ import annotations

import argparse
import pickle

from config import RESULTS_DIR
from data.download_data import download_market_data
from phases import phase0, phase1, phase2, phase3, phase35, phase4

_CACHE_FILE   = RESULTS_DIR / "cache_phases_012.pkl"
_CACHE_FILE_3 = RESULTS_DIR / "cache_phases_03.pkl"


def _save_cache(path, payload: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[cache] Guardado: {path}")


def _load_cache(path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        payload = pickle.load(f)
    print(f"[cache] Cargado desde: {path}  (borrar el fichero para recomputar)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline QRC+QNA — fases 0–4",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Mostrar gráficos en pantalla además de guardarlos",
    )
    parser.add_argument(
        "--no-plots", dest="no_plots", action="store_true",
        help="No generar ni guardar ningún gráfico (más rápido)",
    )
    parser.add_argument(
        "--cache", action="store_true",
        help="Cachear outputs de fases 0-2 en disco y reutilizarlos",
    )
    parser.add_argument(
        "--cache3", action="store_true",
        help="Cachear outputs de fases 0-3.5 en disco; permite ejecutar solo fase 4",
    )
    parser.add_argument(
        "--s-opt", dest="s_opt", type=str, default=None,
        help="Features para S_opt separadas por coma (omite Phases A y B). "
             "Ejemplo: --s-opt lam_qews,dqews_5,tt_qews,rsi_14,macd",
    )
    parser.add_argument(
        "--tau-init", dest="tau_init", type=float, default=None,
        help="τ inicial para Phase C (usar con --s-opt). Ejemplo: --tau-init 1.0",
    )
    args = parser.parse_args()

    # --no-plots usa show=True internamente: las fases calculan
    # plot_dir = None cuando show=True, por lo que _savefig cierra
    # las figuras sin guardarlas ni mostrarlas.
    show = False if args.no_plots else args.show

    # ── Datos de mercado ──────────────────────────────────────────────────────
    close, volume = download_market_data()

    # ── Caché fase 3 (cubre fases 0-3.5) ─────────────────────────────────────
    cache3 = _load_cache(_CACHE_FILE_3) if args.cache3 else None

    if cache3 is not None:
        print("\n[main] Usando caché — fases 0-3.5 omitidas.")
        psi                = cache3["psi"]
        dates              = cache3["dates"]
        tickers            = cache3["tickers"]
        clusters           = cache3["clusters"]
        labels             = cache3["labels"]
        X_norm             = cache3["X_norm"]
        candidate_features = cache3["candidate_features"]
        valid_mask         = cache3["valid_mask"]
        cls_results        = cache3["cls_results"]
        baseline_metrics   = cache3["baseline_metrics"]
        O_full             = cache3["O_full"]
        dates_O            = cache3["dates_O"]
        idx_tr             = cache3["idx_tr"]
        idx_va             = cache3["idx_va"]
        idx_te             = cache3["idx_te"]
        O_train            = cache3["O_train"]
        O_val              = cache3["O_val"]
        O_test             = cache3["O_test"]
        dates_O_train      = cache3["dates_O_train"]
        dates_O_val        = cache3["dates_O_val"]
        dates_O_test       = cache3["dates_O_test"]
        y_cls_train_arr    = cache3["y_cls_train_arr"]
        y_cls_val_arr      = cache3["y_cls_val_arr"]
        y_cls_test_arr     = cache3["y_cls_test_arr"]
    else:
        # ── Fases 0-2 (cacheable) ─────────────────────────────────────────────
        cache = _load_cache(_CACHE_FILE) if (args.cache or args.cache3) else None

        if cache is not None:
            print("\n[main] Usando caché — fases 0-2 omitidas.")
            psi                = cache["psi"]
            dates              = cache["dates"]
            tickers            = cache["tickers"]
            clusters           = cache["clusters"]
            labels             = cache["labels"]
            eri                = cache["eri"]
            qews               = cache["qews"]
            event_mask         = cache["event_mask"]
            X_norm             = cache["X_norm"]
            candidate_features = cache["candidate_features"]
            valid_mask         = cache["valid_mask"]
            corr_matrices      = cache["corr_matrices"]
        else:
            psi, dates, tickers, clusters, labels = phase0.run(
                close, volume, show=show
            )
            eri, qews, event_mask = phase1.run(psi, dates, close)
            X_norm, candidate_features, valid_mask, corr_matrices = phase2.run(
                psi, close, volume, dates, eri, qews, clusters, labels, show=show
            )

            if args.cache or args.cache3:
                _save_cache(_CACHE_FILE, {
                    "psi": psi, "dates": dates, "tickers": tickers,
                    "clusters": clusters, "labels": labels,
                    "eri": eri, "qews": qews, "event_mask": event_mask,
                    "X_norm": X_norm, "candidate_features": candidate_features,
                    "valid_mask": valid_mask, "corr_matrices": corr_matrices,
                })

        # ── Fase 3 ────────────────────────────────────────────────────────────
        print("\n[main] Inputs para phase3.run:")
        print(f"  X_norm:             shape={X_norm.shape}  dtype={X_norm.dtypes.iloc[0]}")
        print(f"  candidate_features: {len(candidate_features)} features → {candidate_features}")
        print(f"  valid_mask:         {valid_mask.sum()}/{len(valid_mask)} válidos")
        print(f"  dates:              {len(dates)} fechas  [{dates[0].date()} … {dates[-1].date()}]")
        print(f"  close:              shape={close.shape}  tickers={list(close.columns[:5])}…")
        print(f"  clusters:           {len(clusters)} clusters")
        print(f"  labels:             {labels.value_counts().to_dict()}")
        (cls_results, baseline_metrics,
         O_full, dates_O, idx_tr, idx_va, idx_te,
         O_train, O_val, O_test,
         dates_O_train, dates_O_val, dates_O_test,
         y_cls_train_arr, y_cls_val_arr, y_cls_test_arr) = phase3.run(
            X_norm, candidate_features, valid_mask, dates, close,
            clusters, labels, show=show,
        )

        # ── Fase 3.5 ──────────────────────────────────────────────────────────
        phase35.run(
            cls_results, baseline_metrics,
            O_full, dates_O, idx_tr, idx_va, idx_te,
            O_train, O_val, O_test,
            dates_O_train, dates_O_val, dates_O_test,
            y_cls_train_arr, y_cls_val_arr, y_cls_test_arr,
            X_norm, candidate_features, clusters, show=show,
        )

        if args.cache3:
            _save_cache(_CACHE_FILE_3, {
                "psi": psi, "dates": dates, "tickers": tickers,
                "clusters": clusters, "labels": labels,
                "X_norm": X_norm, "candidate_features": candidate_features,
                "valid_mask": valid_mask,
                "cls_results": cls_results, "baseline_metrics": baseline_metrics,
                "O_full": O_full, "dates_O": dates_O,
                "idx_tr": idx_tr, "idx_va": idx_va, "idx_te": idx_te,
                "O_train": O_train, "O_val": O_val, "O_test": O_test,
                "dates_O_train": dates_O_train, "dates_O_val": dates_O_val,
                "dates_O_test": dates_O_test,
                "y_cls_train_arr": y_cls_train_arr, "y_cls_val_arr": y_cls_val_arr,
                "y_cls_test_arr": y_cls_test_arr,
            })
 
    # ── Fase 4 ────────────────────────────────────────────────────────────────
    s_opt_list = ([f.strip() for f in args.s_opt.split(",")]
                  if args.s_opt else None)
    
    
    phase4.run(
        X_norm, candidate_features, valid_mask,
        dates, close, clusters, labels,
        O_full=O_full, dates_O=dates_O,
        idx_tr=idx_tr, idx_va=idx_va, idx_te=idx_te,
        O_train=O_train, O_val=O_val, O_test=O_test,
        dates_O_train=dates_O_train, dates_O_val=dates_O_val,
        dates_O_test=dates_O_test,
        y_cls_train_arr=y_cls_train_arr, y_cls_val_arr=y_cls_val_arr,
        y_cls_test_arr=y_cls_test_arr,
        cls_results=cls_results, show=show,
        s_opt_override=s_opt_list,
        tau_init_override=args.tau_init,
    )


if __name__ == "__main__":
    main()
