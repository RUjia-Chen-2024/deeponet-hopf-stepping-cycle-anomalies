"""Export derived event/peak tables and the small refinement sample without marking a full cache ready."""
import hashlib
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent
def main():
    dest=HERE/'compact';dest.mkdir(exist_ok=True)
    artifact=dest/'event_cache.tar.gz'
    n=0
    with tarfile.open(artifact,'w:gz',compresslevel=2) as stream:
        for folder in ['records','seeds','sensitivity']:
            ready=sorted((HERE/folder).rglob('READY.json'))
            assert len(ready)==(105 if folder=='seeds' else 21)
            for path in ready:
                stream.add(path,arcname=str(path.parent.relative_to(HERE)/'source_metadata.json'),recursive=False)
                for f in sorted(path.parent.glob('*.npz')):
                    stream.add(f,arcname=str(f.relative_to(HERE)),recursive=False)
                    n+=1
    with artifact.open('rb') as source:
        digest=hashlib.sha256()
        for b in iter(lambda:source.read(1<<20),b''):digest.update(b)
    (dest/'manifest.json').write_text(json.dumps(dict(archive=artifact.name,bytes=artifact.stat().st_size,
        sha256=digest.hexdigest(),npz_files=n,main_records=21,inference_seed_records=105,refinement_records=21,
        full_ensemble_files_omitted=['z.npy','force.npy'],extract_under='rollout/compact/',
        contents='First-event times, accepted peaks, metadata, seed events, 8-origin paired 2.5-ms sample for each record.',
        full_rebuild='From the project root run python rollout/run_all.py, then python rollout/extra_refinement.py.'),indent=2))

if __name__=='__main__':main()
