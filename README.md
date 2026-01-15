# PrivQJ — Basic Algorithm Implementation

This program implements the basic PrivQJ algorithm.

## Running Instructions

1. Change into the `PrivQJ/` directory and run:

	```bash
	bash auto_run_cmake.sh
	```

	This compiles the source files.

2. Configure network bandwidth and latency by running:

	```bash
	sudo bash netconfig.sh [lan|wan1|wan2|wan3|wan4]
	```

3. Change to the `build/bin` directory. In one terminal run:

	```bash
	./<binary_name> r=1
	```

	In another terminal run:

	```bash
	./<binary_name> r=2
	```


