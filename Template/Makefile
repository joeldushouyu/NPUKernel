.PHONY: all clean host1 host2 host3


all: host1 host2 host3

host1:
	$(MAKE) -C host1 all
	$(MAKE) -C host1 run

host2:
	$(MAKE) -C host2 all
	$(MAKE) -C host2 run

host3:
	$(MAKE) -C host3 all
	$(MAKE) -C host3 run

clean:
	$(MAKE) -C host1 clean
	$(MAKE) -C host2 clean 
	$(MAKE) -C host3 clean 
	rm -rf build