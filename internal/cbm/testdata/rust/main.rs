mod worker;
mod alternate;
use crate::alternate::Alternate;
use crate::worker::Worker;

fn dispatch(worker: Worker, alternate: Alternate) {
    worker.execute();
    alternate.stop();
}
