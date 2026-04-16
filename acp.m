% ============================================================
% ACP (Analyse en Composantes Principales) pour la combinaison linéaire
% ============================================================

clear; clc;

% ------------------------------------------------------------
% 1. Génération de la matrice A (identique à la Partie 1)
% ------------------------------------------------------------
n = 100; p = 10; rho = 0.8;
A_tilde = randn(n, p);
for j = 2:p
    A_tilde(:,j) = rho * A_tilde(:,j-1) + sqrt(1 - rho^2) * randn(n,1);
end
mu = (0:p-1)*10 + 10;
s = linspace(1, 1000, p);
A = zeros(n, p);
for j = 1:p
    A(:,j) = sqrt(s(j)) * A_tilde(:,j) + mu(j);
end

beta_exact = [0.628; -0.630; 1.602; -0.555; 0.199; 1.717; -0.006; -0.536; -0.183; 0.759];
y = A * beta_exact + 0.1 * randn(n,1);

% ------------------------------------------------------------
% 2. Création de la combinaison linéaire
% ------------------------------------------------------------
fprintf('========================================\n');
fprintf('ACP POUR COMBINAISON LINEAIRE\n');
fprintf('colonne11 = colonne1 + 2*colonne3\n');
fprintf('========================================\n');

A_ext = [A, A(:,1) + 2*A(:,3)];
[n, p_ext] = size(A_ext);
fprintf('Taille de A_ext : %d lignes, %d colonnes\n\n', n, p_ext);

% ------------------------------------------------------------
% 3. ACP : centrage + PCA
% ------------------------------------------------------------
fprintf('--- ANALYSE EN COMPOSANTES PRINCIPALES ---\n');

% Centrage des données (soustraire la moyenne de chaque colonne)
A_centree = A_ext - mean(A_ext, 1);

% PCA via SVD
[U, S, V] = svd(A_centree, 'econ');

% Valeurs propres (variance expliquée par chaque composante)
valeurs_propres = diag(S).^2 / (n - 1);
variance_cumulee = cumsum(valeurs_propres) / sum(valeurs_propres);

fprintf('Valeurs propres (variance) :\n');
for k = 1:length(valeurs_propres)
    fprintf('  Composante %d : %.2e (%.1f%% cumule)\n', ...
            k, valeurs_propres(k), 100*variance_cumulee(k));
end
fprintf('\n');

% ------------------------------------------------------------
% 4. Sélection du nombre de composantes à garder
% ------------------------------------------------------------
% On garde les composantes qui expliquent 99.9% de la variance
tol_variance = 0.999;
r = find(variance_cumulee >= tol_variance, 1);
fprintf('Nombre de composantes a garder (%.1f%% variance) : %d\n', 100*tol_variance, r);
fprintf('(La derniere composante correspond a la redondance)\n\n');

% ------------------------------------------------------------
% 5. Régression sur les composantes principales
% ------------------------------------------------------------
fprintf('--- REGRESSION SUR LES COMPOSANTES PRINCIPALES ---\n');

% On garde les r premières composantes
U_r = U(:, 1:r);

% Régression de y sur les composantes
gamma = (U_r' * U_r) \ (U_r' * y);

% Reconstruction de beta dans l'espace original
% y = U_r * gamma = (A_centree * V_r) * gamma
% Donc beta_original = V_r * gamma
V_r = V(:, 1:r);
beta_acp = V_r * gamma;

% Attention : on a travaillé sur A_centree, pas sur A_ext
% Pour comparer avec beta_exact_ext, il faut ajuster
% Ici on compare directement la prédiction
err_acp = norm(A_ext * beta_acp - y);
fprintf('Erreur de prediction (ACP) : %f\n', err_acp);

% ------------------------------------------------------------
% 6. Comparaison avec la suppression de la colonne 11
% ------------------------------------------------------------
fprintf('\n--- COMPARAISON ---\n');

A_supp = A_ext;
A_supp(:, 11) = [];
beta_supp = (A_supp' * A_supp) \ (A_supp' * y);
err_supp = norm(beta_supp - beta_exact);
fprintf('Erreur (suppression colonne 11) : %f\n', err_supp);

fprintf('\n--- RESUME ---\n');
fprintf('ACP   : erreur = %f\n', err_acp);
fprintf('Suppression col11 : erreur = %f\n', err_supp);