% ============================================================
% SVD (Singular Value Decomposition) pour la combinaison linéaire
% ============================================================
% Objectif : utiliser la pseudo-inverse de Moore-Penrose
%            en ignorant les petites valeurs singulières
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
fprintf('SVD POUR COMBINAISON LINEAIRE\n');
fprintf('colonne11 = colonne1 + 2*colonne3\n');
fprintf('========================================\n');

A_ext = [A, A(:,1) + 2*A(:,3)];
beta_exact_ext = [beta_exact; 0];
[n, p_ext] = size(A_ext);
fprintf('Taille de A_ext : %d lignes, %d colonnes\n\n', n, p_ext);

% ------------------------------------------------------------
% 3. SVD
% ------------------------------------------------------------
fprintf('--- DECOMPOSITION SVD ---\n');

[U, S, V] = svd(A_ext, 'econ');
sigma = diag(S);

fprintf('Valeurs singulieres :\n');
for k = 1:length(sigma)
    fprintf('  sigma(%d) = %.2e\n', k, sigma(k));
end
fprintf('\n');

% ------------------------------------------------------------
% 4. Détermination du seuil
% ------------------------------------------------------------
% Seuil standard : tol = max(sigma) * eps * n
tol = max(sigma) * eps * n;
r = sum(sigma > tol);

fprintf('Seuil choisi : %.2e\n', tol);
fprintf('Nombre de valeurs singulieres conservees : %d / %d\n\n', r, p_ext);

% ------------------------------------------------------------
% 5. Pseudo-inverse de Moore-Penrose
% ------------------------------------------------------------
fprintf('--- PSEUDO-INVERSE ---\n');

% On garde seulement les r premières colonnes
U_r = U(:, 1:r);
V_r = V(:, 1:r);
Sigma_r_inv = diag(1 ./ sigma(1:r));

% Solution par SVD (pseudo-inverse)
beta_svd = V_r * (Sigma_r_inv * (U_r' * y));

err_svd = norm(beta_svd - beta_exact_ext);
fprintf('Erreur SVD : %f\n', err_svd);

% ------------------------------------------------------------
% 6. Test de stabilité
% ------------------------------------------------------------
fprintf('\n--- TEST DE STABILITE ---\n');

epsilon = 1e-10;
A_bruitee = A_ext + epsilon * randn(n, p_ext);

[Ub, Sb, Vb] = svd(A_bruitee, 'econ');
sigma_b = diag(Sb);
r_b = sum(sigma_b > tol);
U_rb = Ub(:, 1:r_b);
V_rb = Vb(:, 1:r_b);
Sigma_rb_inv = diag(1 ./ sigma_b(1:r_b));
beta_svd_bruit = V_rb * (Sigma_rb_inv * (U_rb' * y));

variation_svd = norm(beta_svd_bruit - beta_svd);
fprintf('Variation SVD : %.2e\n', variation_svd);

if variation_svd < 1e-8
    fprintf('=> SVD stable\n');
else
    fprintf('=> SVD instable\n');
end

% ------------------------------------------------------------
% 7. Comparaison avec la suppression de la colonne 11
% ------------------------------------------------------------
fprintf('\n--- COMPARAISON AVEC SUPPRESSION COLONNE 11 ---\n');

A_supp = A_ext;
A_supp(:, 11) = [];
beta_supp = (A_supp' * A_supp) \ (A_supp' * y);
err_supp = norm(beta_supp - beta_exact);
fprintf('Erreur (suppression colonne 11) : %f\n', err_supp);

% ------------------------------------------------------------
% 8. Résumé
% ------------------------------------------------------------
fprintf('\n========================================\n');
fprintf('RESUME\n');
fprintf('========================================\n');
fprintf('SVD                 : erreur = %f, variation = %.2e\n', err_svd, variation_svd);
fprintf('Suppression col11   : erreur = %f\n', err_supp);