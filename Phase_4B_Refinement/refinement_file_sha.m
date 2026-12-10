function hash=refinement_file_sha(path)
f=fopen(path,'rb'); assert(f>=0);
cleanup=onCleanup(@() fclose(f));
d=java.security.MessageDigest.getInstance('SHA-256');
while ~feof(f)
    bytes=fread(f,2^20,'*int8');
    d.update(bytes);
end
hash=lower(reshape(dec2hex(typecast(d.digest(),'uint8'),2).',1,[]));
end
