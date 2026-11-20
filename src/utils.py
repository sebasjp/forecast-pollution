def fix_colnames(x):
    """Nombres de columnas en minúscula y sin puntos (pm2.5 -> pm2_5)."""
    return x.str.lower().str.replace(".", "_")
