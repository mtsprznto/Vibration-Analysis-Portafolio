% matlab_scripts/build_tacho.m
function tPulse = build_tacho(TT)
    fs = TT.Properties.UserData.fs;
    
    if ~ismember('rpm', TT.Properties.VariableNames)
        error('No existe rpm para reconstruir tacho');
    end
    
    t = seconds(TT.Time); rpm = TT.rpm(:);
    theta = cumsum(rpm/60/fs*2*pi);                 % ángulo acumulado
    revIdx = find(diff(floor(theta/(2*pi))) > 0);    % cruces de 2π
    tPulse = t(revIdx);
    
    % QA: monotonicidad
    assert(all(diff(tPulse) > 0), 'Pulsos de tacómetro deben ser crecientes');
    
    end