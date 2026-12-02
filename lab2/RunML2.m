clear variables; close all; clc;

disp("Jakub Swierczynski");

rng(1);

[X, Y] = ReadData;
X = MapFea(X);
ratio = [0.70, 0.15, 0.15];

[Xtr, Ytr, Xval, Yval, Xte, Yte] = SplitData(X, Y, ratio);

[Xtr, mu, sig] = StdFea(Xtr);
[Xval, ~, ~] = StdFea(Xval, mu, sig);
[Xte, ~, ~] = StdFea(Xte, mu, sig);

disp("Zbior uczacy:");
disp(size(Xtr));
disp("Zbior walidacyjny:");
disp(size(Xval));
disp("Zbior testowy:");
disp(size(Xte));

Xref = StdFea(X);
ThetaRef = [0.1; 0.2; 0.3; 0.4; 0.5; 0.6];

[Jref, dJref] = CostFun(Xref, Y, ThetaRef);
NumdJref = NumGrad(Xref, Y, ThetaRef);

disp("Koszt kontrolny:");
disp(Jref);
disp("Gradient analityczny i numeryczny:");
disp([dJref, NumdJref]);

% Uczenie test
Theta0 = zeros(size(Xtr, 2), 1);
[ThetaOpt, JOpt] = FindTheta(Theta0, Xtr, Ytr);

disp("Hipoteza: h(x) = sigmoid(x_std * ThetaOpt)");
disp("Wagi dla kolumn: 1, v, alpha, v*alpha, v^2, alpha^2");
disp(ThetaOpt);
disp("Koszt na zbiorze uczacym:");
disp(JOpt);

% Ocena test
p = sigmoid(Xte * ThetaOpt);
Z = (p >= 0.5);
accuracy = 100 * mean(Z == Yte);
CM = ConfMatrix(Yte, Z);

fprintf('Dokladnosc na zbiorze testowym: %.2f%%\n', accuracy);
disp("Macierz bledow: wiersze = rzeczywiste, kolumny = przewidziane");
disp(CM);

% Wykres danych i nauczonej granicy
figure;
PlotBoundry(X, Y, ThetaOpt, mu, sig);
function [X, Y] = ReadData
    data = load('VB_data.mat');
    X = double(data.X');
    Y = double(data.Y(:));
end

function X = MapFea(X)
    v = X(:,1);
    alpha = X(:,2);
    X = [ones(size(X, 1),1), v, alpha, v.*alpha, v.^2, alpha.^2];
end

function [X, mu, sig] = StdFea(X, mu, sig)
    if nargin < 2 || isempty(mu)
        mu = mean(X,1);
    end
    if nargin < 3 || isempty(sig)
        sig = std(X, 0, 1);
    end
    X(:,2:end) = (X(:,2:end)-mu(2:end))./sig(2:end);
end

function [Xtr, Ytr, Xval, Yval, Xte, Yte] = SplitData(X, Y, ratio)
    m = size(X, 1);
    idx = randperm(m);
    X = X(idx, :);
    Y = Y(idx, :);
    nTr = floor(m*ratio(1));
    nVal = floor(m*ratio(2));

    Xtr = X(1:nTr,:);
    Ytr = Y(1:nTr,:);

    Xval = X(nTr+1:nTr+nVal,:);
    Yval = Y(nTr+1:nTr+nVal,:);

    Xte = X(nTr+nVal+1:end,:);
    Yte = Y(nTr+nVal+1:end,:);
end

function Y = sigmoid(X)
    Y = 1./(1+exp(-X));
end

function [J, dJ] = CostFun(X, Y, Theta)
    m = size(X,1);
    z = X*Theta;
    h = sigmoid(z);

    s = (1-2*Y).*z;
    
    J = mean(max(s,0) + log1p(exp(-abs(s))));
    dJ = X'*(h-Y)/m;
end

function NumdJ = NumGrad(X, Y, Theta)
     delta = 0.0001;
     NumdJ = zeros(size(Theta));
    
     for j=1:length(Theta)
        ThetaPlus = Theta;
        ThetaMinus = Theta;
    
        ThetaPlus(j) = Theta(j) + delta;
        ThetaMinus(j) = Theta(j) - delta;
    
        JPlus = CostFun(X, Y, ThetaPlus);
        JMinus = CostFun(X, Y, ThetaMinus);
        NumdJ(j) = (JPlus - JMinus)/(2*delta);
     end
end

function [ThetaOpt, JOpt] = FindTheta(Theta0, X, Y)
    options = optimoptions('fminunc', 'SpecifyObjectiveGradient', true);
    [ThetaOpt, JOpt] = fminunc(@(Theta) CostFun(X, Y, Theta), Theta0, options);
end

function PlotData(X, Y)
    plot(X(Y == 0, 2), X(Y == 0, 3), 'rx');
    hold on;
    plot(X(Y == 1, 2), X(Y == 1, 3), 'bo');
    
    xlabel('Predkosc poczatkowa [m/s]');
    ylabel('Kat uderzenia [stopnie]');
end

function PlotBoundry(X, Y, Theta, mu, sig)
    PlotData(X, Y);
    
    v = linspace(min(X(:,2)), max(X(:,2)), 150);
    alpha = linspace(min(X(:,3)), max(X(:,3)), 150);
    [V, A] = meshgrid(v, alpha);
    
    Xgrid = MapFea([V(:), A(:)]);
    Xgrid = StdFea(Xgrid, mu, sig);
    z = Xgrid * Theta;
    
    contour(V, A, reshape(z, size(V)), [0 0], 'k', 'LineWidth', 2);
    legend('Serwis bledny', 'Serwis poprawny', 'Granica');
    title('Klasyfikacja');
    hold off;
end

function CM = ConfMatrix(Y, Z)
    CM = zeros(2, 2);
    
    CM(1,1) = sum((Y == 0) & (Z == 0));
    CM(1,2) = sum((Y == 0) & (Z == 1));
    CM(2,1) = sum((Y == 1) & (Z == 0));
    CM(2,2) = sum((Y == 1) & (Z == 1));
end