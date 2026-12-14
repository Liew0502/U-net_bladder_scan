function phase7_write_text(path,txt)
f=fopen(path,'wt','n','UTF-8'); assert(f>=0);
closeFile=onCleanup(@() fclose(f));
fprintf(f,'%s\n',txt);
end
