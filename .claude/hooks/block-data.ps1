# Bloque toute commande shell de Claude qui toucherait aux données confidentielles.
# Reçoit le JSON de l'appel d'outil sur stdin ; code de sortie 2 = commande refusée.
$payload = [Console]::In.ReadToEnd() | ConvertFrom-Json
$cmd = [string]$payload.tool_input.command

$pattern = '(?i)(\bdata[\\/]|\bdonnees[\\/]|\.sas7bdat|\.xpt\b|\.parquet|\.feather|\.rds\b|\.rdata\b|\.rda\b|\.pkl\b|\.pickle\b|read_sas|pyreadstat|haven::|read_sas7bdat)'

if ($cmd -match $pattern) {
    [Console]::Error.WriteLine("Commande bloquee : acces aux donnees confidentielles interdit (motif detecte : '$($Matches[0])').")
    exit 2
}
exit 0
