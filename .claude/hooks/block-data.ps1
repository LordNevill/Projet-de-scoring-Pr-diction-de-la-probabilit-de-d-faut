# Bloque toute commande shell de Claude qui pourrait lire des donnees confidentielles.
# Recoit le JSON de l'appel d'outil sur stdin ; code de sortie 2 = commande refusee.
$payload = [Console]::In.ReadToEnd() | ConvertFrom-Json
$cmd = [string]$payload.tool_input.command

# 1. Chemins, formats de donnees et fonctions d'import
$dataPattern = '(?i)(\bdata[\\/]|\bdonnees[\\/]|\.sas7bdat|\.sas7bcat|\.xpt\b|\.csv\b|\.xlsx?\b|\.parquet|\.feather|\.dta\b|\.sav\b|\.rds\b|\.rdata\b|\.rda\b|\.pkl\b|\.pickle\b|\.ipynb\b|read_sas|read_csv|read_excel|read_parquet|pyreadstat|haven::|import-csv)'

# 2. Tout interpreteur capable d'executer du code (Python, R, SAS, Jupyter)
$interpPattern = '(?i)(?<![\w.-])(python\d*(\.\d+)?|pythonw|py|ipython|jupyter|rscript|r\.exe|sas)(\.exe)?(?![\w.-])'

foreach ($p in @($dataPattern, $interpPattern)) {
    if ($cmd -match $p) {
        [Console]::Error.WriteLine("Commande bloquee : acces aux donnees confidentielles interdit (motif detecte : '$($Matches[0])'). L'utilisateur execute lui-meme le code sur les donnees.")
        exit 2
    }
}
exit 0
