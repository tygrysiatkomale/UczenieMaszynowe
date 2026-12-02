clear variables; close all; clc;

disp("Jakub Swierczynski");

rng(1);

[X, Y] = ReadData;

fprintf('\nLiczba przykladow: %d\n', size(X,1));

Xcheck=MapFea(X);

[Xcheck, muCheck, sigCheck] = StdFea(Xcheck);

ThetaCheck = [1; 2; 3; 4; 5];

[Jcheck, gradCheck] = CostFun(Xcheck, Y, ThetaCheck);

gradNum = NumGrad(Xcheck, Y, ThetaCheck);

%  sprawdzenie
fprintf('\nSrednie cech:\n');
disp(muCheck);

fprintf('\nOdchylenia standardowe cech:\n');
disp(sigCheck);

fprintf('Kosz kontrolny: %.4f (oczekiwany 50.8514)\n', Jcheck);

fprintf('\nGradient analityczny i numeryczny\n');
disp([gradCheck, gradNum]);

relativeError = norm(gradCheck - gradNum) / max(1, norm(gradCheck) + norm(gradNum));

fprintf('Wzgledna roznica gradientow: %.3e\n', relativeError);
% 
% Podzial danych
ratio = [0.70, 0.15, 0.15];
[Xtr, Ytr, Xval, Yval, Xte, Yte] = SplitData(X, Y, ratio);

fprintf('\nZbior uczacy: %d\n', size(Xtr,1));
fprintf('Zbior walidacyjny: %d\n', size(Xval,1));
fprintf('Zbior testowy: %d\n', size(Xte,1));
%
% Mapowanie cech

Xtr = MapFea(Xtr);
Xval = MapFea(Xval);
Xte = MapFea(Xte);
%
% Standaryzacja
[Xtr, mu, sig] = StdFea(Xtr);
Xval = StdFea(Xval, mu ,sig);
Xte = StdFea(Xte, mu, sig);
%
% Uczenie
Theta0 = zeros(size(Xtr,2),1);
[ThetaOpt, JOpt] = FindTheta(Theta0, Xtr, Ytr);
%
% Ocena modelu
Jval = CostFun(Xval, Yval, ThetaOpt);
Jte = CostFun(Xte, Yte, ThetaOpt);

Ypred = Xte * ThetaOpt;
rmse = sqrt(mean((Ypred-Yte).^2));
mae = mean(abs(Ypred-Yte));


fprintf('\n\nHipoteza:\n');
disp('h = theta0 + theta1*zT + theta2*zt + theta3*zT2 + theta4*zt2');
disp('zT, zt, zT2, zt2 oznaczaja cechy T, t, T^2, t^2 po standaryzacji.');

fprintf('\nWspółczynniki theta:');
disp(ThetaOpt);

disp('Hiperparametry:');
disp('Cechy: 1, T, t, T^2, t^2');
disp('Podział danych: 70% / 15% / 15%');
disp('Krok uczenia alpha: 0.1');
disp('Maksymalna liczba iteracji: 1000000');
disp('Tolerancja normy gradientu: 1e-8');

fprintf('\nKoszt uczący:      %.8f\n', JOpt);
fprintf('Koszt walidacyjny: %.8f\n', Jval);
fprintf('Koszt testowy:     %.8f\n', Jte);

fprintf('RMSE testowe: %.4f %%\n', 100 * rmse);
fprintf('MAE testowe:  %.4f %%\n', 100 * mae);

% Wykres ferrytu
[Tgrid, tgrid] = meshgrid(linspace(min(X(:, 1)), max(X(:, 1)), 60), linspace(min(X(:, 2)), max(X(:, 2)), 60));
Xgrid = [Tgrid(:), tgrid(:)];
Xgrid = MapFea(Xgrid);
Xgrid = StdFea(Xgrid, mu, sig);
Ygrid = reshape(Xgrid * ThetaOpt, size(Tgrid));
figure;
surf(Tgrid, tgrid, 100 * Ygrid, 'EdgeColor', 'none', 'FaceAlpha', 0.8);
hold on;
scatter3(X(:, 1), X(:, 2), 100 * Y, 12, 'k', 'filled');
xlabel('Temperatura T [°C]');
ylabel('Czas t [s]');
zlabel('Udzial ferrytu [%]');
title('Udzial ferrytu');
legend('Model', 'Dane', 'Location', 'best');
grid on;
view(135, 25);
colorbar;

function [X, Y] = ReadData
    data=load('LC_data.mat');
    X=data.X';
    Y=data.Ff(:);
end

function X = MapFea(X)
    T=X(:,1);
    t=X(:,2);

    X = [ones(size(X,1),1), T, t, T.^2, t.^2];
end

function [X, mu, sig] = StdFea(X, mu, sig)
    if nargin < 2
        mu = mean (X,1);
        sig = std(X,0,1);
    end

    variableColumns = sig > 0;
    X(:, variableColumns) = (X(:,variableColumns) - mu(variableColumns)) ./sig(variableColumns);
end

function [Xtr, Ytr, Xval, Yval, Xte, Yte] = SplitData(X, Y, ratio)
    m = size(X, 1);
    order = randperm(m);
    ntr = floor(ratio(1)*m);
    nval = floor(ratio(2)*m);

    idxTr = order(1:ntr);
    idxVal = order(ntr + 1:ntr + nval);
    idxTe = order(ntr + nval + 1:end);

    Xtr = X(idxTr, :);
    Ytr = Y(idxTr);

    Xval = X(idxVal, :);
    Yval = Y(idxVal);

    Xte = X(idxTe, :);
    Yte = Y(idxTe);
end

function [J, dJ] = CostFun(X, Y, Theta)
    m = size(X, 1);
    error = X*Theta-Y;
    J = (error.'*error) / (2*m);
    dJ = (X.' * error) / m;
end

function NumdJ = NumGrad(X, Y, Theta)
    epsilon = 1e-5;
    NumdJ = zeros(size(Theta));
    for j=1:numel(Theta)
        step = zeros(size(Theta));
        step(j) = epsilon;
    
        Jplus = CostFun(X, Y, Theta+step);
        Jminus = CostFun(X, Y, Theta-step);
        NumdJ(j) = (Jplus-Jminus)/(2*epsilon);
    end
end

function [ThetaOpt, JOpt] = FindTheta(Theta0, X, Y)
    alpha = 0.1;
    maxIter = 1000000;
    tolerance = 1e-8;
    ThetaOpt = Theta0;
    converged = false;

    for iteration = 1:maxIter
        [~, gradient] = CostFun(X, Y, ThetaOpt);

        if norm(gradient) < tolerance
            converged = true;
            break;
        end
        ThetaOpt = ThetaOpt - alpha * gradient;
    end

    JOpt = CostFun(X, Y, ThetaOpt);
    fprintf('\nLiczba iteracji uczenia: %d', iteration);
    if ~converged 
        fprintf('\nOsiagnieto limit iteracji przed spelnieniem tolerancji\n');
    end
end