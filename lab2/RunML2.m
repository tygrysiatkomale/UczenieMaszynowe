clear variables; close all; clc;

disp("Jakub Swierczynski");

rng(1);

[X, Y] = ReadData;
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

end

function [J, dJ] = CostFun(X, Y, Theta)

end

function NumdJ = NumGrad(X, Y, Theta)

end

function [ThetaOpt, JOpt] = FindTheta(Theta0, X, Y)

end

function PlotData(X, Y)

end

function PlotBoundry(X, Y, Theta, mu, sig)

end

function CM = ConfMatrix(Y, Z)

end